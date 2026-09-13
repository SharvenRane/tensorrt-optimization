#include "trt_engine.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

#include <NvOnnxParser.h>

namespace trtx {

using namespace nvinfer1;

void Logger::log(Severity severity, const char* msg) noexcept {
    if (severity <= min_) std::cerr << "[trt] " << msg << "\n";
}

BuildReport build_engine(const std::string& onnx_path, const std::string& plan_path,
                         const BuildOptions& opts, Logger& logger) {
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    if (!builder) throw std::runtime_error("createInferBuilder failed");
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::string err = "ONNX parse failed:";
        for (int i = 0; i < parser->getNbErrors(); ++i) err += std::string(" ") + parser->getError(i)->desc();
        throw std::runtime_error(err);
    }

    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, opts.workspace_bytes);
    if (opts.precision == Precision::kFP16) {
        // Weakly typed precision flags are deprecated in TensorRT 10.x in favour of strongly
        // typed networks, but they remain the direct equivalent of the Python benchmark.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        config->setFlag(BuilderFlag::kFP16);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    } else {
        config->clearFlag(BuilderFlag::kTF32);  // genuine FP32, not TF32 convolutions
    }

    ITensor* input = network->getInput(0);
    Dims d = input->getDimensions();  // -1 x 3 x H x W
    auto dims_for = [&](int n) { return Dims4(n, d.d[1], d.d[2], d.d[3]); };
    IOptimizationProfile* profile = builder->createOptimizationProfile();
    profile->setDimensions(input->getName(), OptProfileSelector::kMIN, dims_for(opts.min_batch));
    profile->setDimensions(input->getName(), OptProfileSelector::kOPT, dims_for(opts.opt_batch));
    profile->setDimensions(input->getName(), OptProfileSelector::kMAX, dims_for(opts.max_batch));
    config->addOptimizationProfile(profile);

    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    auto t1 = std::chrono::steady_clock::now();
    if (!plan) throw std::runtime_error("buildSerializedNetwork failed");

    std::ofstream out(plan_path, std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    if (!out) throw std::runtime_error("could not write " + plan_path);

    BuildReport r;
    r.seconds = std::chrono::duration<double>(t1 - t0).count();
    r.plan_bytes = plan->size();
    return r;
}

Engine::Engine(const std::string& plan_path, Logger& logger) {
    std::ifstream in(plan_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open plan " + plan_path);
    std::vector<char> blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    runtime_.reset(createInferRuntime(logger));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("deserializeCudaEngine failed for " + plan_path);
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("createExecutionContext failed");

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == TensorIOMode::kINPUT) input_ = name;
        else output_ = name;
    }
    if (input_.empty() || output_.empty()) throw std::runtime_error("engine needs one input and one output");
    if (engine_->getTensorDataType(input_.c_str()) != DataType::kFLOAT ||
        engine_->getTensorDataType(output_.c_str()) != DataType::kFLOAT)
        throw std::runtime_error("expected float32 engine IO");
    Dims od = engine_->getTensorShape(output_.c_str());
    num_classes_ = static_cast<int>(od.d[od.nbDims - 1]);
}

Engine::~Engine() = default;

void Engine::infer(int batch, int height, int width, float* input, float* output, cudaStream_t stream) {
    if (!context_->setInputShape(input_.c_str(), Dims4(batch, 3, height, width)))
        throw std::runtime_error("setInputShape rejected the batch size");
    context_->setTensorAddress(input_.c_str(), input);
    context_->setTensorAddress(output_.c_str(), output);
    if (!context_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}

}  // namespace trtx
