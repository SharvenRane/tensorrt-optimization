// Thin RAII wrapper over the TensorRT C++ API: build a serialized engine from ONNX, load it,
// and run it on caller owned device buffers.
#pragma once

#include <memory>
#include <string>

#include <NvInfer.h>

namespace trtx {

enum class Precision { kFP32, kFP16 };

class Logger : public nvinfer1::ILogger {
public:
    explicit Logger(Severity min = Severity::kWARNING) : min_(min) {}
    void log(Severity severity, const char* msg) noexcept override;

private:
    Severity min_;
};

struct BuildOptions {
    Precision precision = Precision::kFP16;
    int min_batch = 1;
    int opt_batch = 8;
    int max_batch = 32;
    size_t workspace_bytes = size_t(2) << 30;
};

struct BuildReport {
    double seconds = 0.0;
    size_t plan_bytes = 0;
};

// Parse the ONNX file, build an engine and write the serialized plan to plan_path.
BuildReport build_engine(const std::string& onnx_path, const std::string& plan_path,
                         const BuildOptions& opts, Logger& logger);

class Engine {
public:
    Engine(const std::string& plan_path, Logger& logger);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const std::string& input_name() const { return input_; }
    const std::string& output_name() const { return output_; }
    int num_classes() const { return num_classes_; }

    // Runs one batch. input: device float32 N x 3 x H x W, output: device float32 N x C.
    // Enqueues on stream and returns without synchronising.
    void infer(int batch, int height, int width, float* input, float* output, cudaStream_t stream);

private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::string input_, output_;
    int num_classes_ = 0;
};

}  // namespace trtx
