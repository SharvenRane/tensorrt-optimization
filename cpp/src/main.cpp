// trt_pipeline: end to end chest X-ray inference in C++ with TensorRT.
//
//   trt_pipeline build --onnx model.onnx --plan model_fp16.plan --precision fp16
//   trt_pipeline run   --plan model_fp16.plan --images <dir> --split split.json
//                      [--reference reference.json] [--preprocess gpu|cpu] [--batch 8]
//                      [--repeats 20] [--threads 1] [--json out.json]
//
// `run` decodes the test split once, then for every batch: preprocess (CPU reference path, or
// the CUDA kernels), TensorRT inference, and copy back. It reports two things separately:
//   stage breakdown  each stage synchronised, so time is attributed to the stage that spent it
//   end to end       no intermediate synchronisation, one sync per batch, which is the real latency
// NVTX ranges mark every stage so the same binary can be traced with Nsight Systems.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nvtx3/nvToolsExt.h>
#include <omp.h>

#include "gpu.h"
#include "image_io.h"
#include "preprocess_cuda.h"
#include "resample.h"
#include "stats.h"
#include "trt_engine.h"

namespace {

constexpr int kSize = 224;
constexpr size_t kPlane = static_cast<size_t>(kSize) * kSize;

using Args = std::map<std::string, std::string>;

Args parse(int argc, char** argv, int first) {
    Args a;
    for (int i = first; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0 || i + 1 >= argc) throw std::runtime_error("bad argument: " + k);
        a[k.substr(2)] = argv[++i];
    }
    return a;
}

std::string get(const Args& a, const std::string& k, const std::string& def = "") {
    auto it = a.find(k);
    if (it != a.end()) return it->second;
    if (def.empty()) throw std::runtime_error("missing --" + k);
    return def;
}

struct Range {
    explicit Range(const char* name) { nvtxRangePushA(name); }
    ~Range() { nvtxRangePop(); }
};

int cmd_build(const Args& a) {
    trtx::Logger logger;
    trtx::BuildOptions o;
    std::string p = get(a, "precision", "fp16");
    if (p != "fp16" && p != "fp32") throw std::runtime_error("--precision must be fp16 or fp32");
    o.precision = p == "fp16" ? trtx::Precision::kFP16 : trtx::Precision::kFP32;
    o.min_batch = std::stoi(get(a, "min", "1"));
    o.opt_batch = std::stoi(get(a, "opt", "8"));
    o.max_batch = std::stoi(get(a, "max", "32"));
    auto r = trtx::build_engine(get(a, "onnx"), get(a, "plan"), o, logger);
    std::printf("built %s engine in %.1f s, plan %.1f MB\n", p.c_str(), r.seconds, r.plan_bytes / 1e6);
    return 0;
}

struct StageTimes {
    std::vector<double> upload, preprocess, infer, download, end_to_end;
};

void print_summary(const char* name, const std::vector<double>& v, double per) {
    auto s = stats::summarize(v);
    std::printf("  %-12s p50 %8.3f ms  p95 %8.3f ms  per image %7.3f ms\n", name, s.p50, s.p95, s.p50 / per);
}

std::string json_summary(const std::vector<double>& v) {
    auto s = stats::summarize(v);
    char buf[128];
    std::snprintf(buf, sizeof buf, "{\"p50_ms\": %.4f, \"p95_ms\": %.4f, \"mean_ms\": %.4f, \"n\": %zu}", s.p50, s.p95, s.mean, s.n);
    return buf;
}

int cmd_run(const Args& a) {
    const std::string mode = get(a, "preprocess", "gpu");
    if (mode != "gpu" && mode != "cpu") throw std::runtime_error("--preprocess must be gpu or cpu");
    const int batch = std::stoi(get(a, "batch", "8"));
    const int repeats = std::stoi(get(a, "repeats", "20"));
    const std::string image_dir = get(a, "images");

    // Decode once. Decoding is CPU work the GPU cannot help with, so it is reported on its own.
    auto names = io::json_string_array(get(a, "split"), "test_files");
    std::vector<io::GrayImage> images;
    std::vector<std::unique_ptr<gpu::PinnedBuffer<uint8_t>>> pinned;
    std::vector<double> decode_ms;
    int max_w = 0, max_h = 0;
    for (const auto& n : names) {
        auto t0 = stats::Clock::now();
        images.push_back(io::load_gray_png(image_dir + "/" + n));
        decode_ms.push_back(stats::ms_since(t0));
        auto& img = images.back();
        pinned.push_back(std::make_unique<gpu::PinnedBuffer<uint8_t>>(img.pixels.size()));
        std::memcpy(pinned.back()->data(), img.pixels.data(), img.pixels.size());
        max_w = std::max(max_w, img.width);
        max_h = std::max(max_h, img.height);
    }
    const int n_images = static_cast<int>(images.size());

    trtx::Logger logger;
    trtx::Engine engine(get(a, "plan"), logger);
    const int classes = engine.num_classes();

    gpu::Stream stream;
    prep::GpuPreprocessor gp(kSize, kSize, max_w, max_h);
    gpu::DeviceBuffer<float> d_input(static_cast<size_t>(batch) * 3 * kPlane);
    gpu::DeviceBuffer<float> d_output(static_cast<size_t>(batch) * classes);
    gpu::PinnedBuffer<float> h_input(static_cast<size_t>(batch) * 3 * kPlane);
    gpu::PinnedBuffer<float> h_output(static_cast<size_t>(batch) * classes);
    std::vector<float> logits(static_cast<size_t>(n_images) * classes);

    const int threads = std::stoi(get(a, "threads", "1"));
    struct Scratch {
        std::vector<uint8_t> mid, small;
    };
    std::vector<Scratch> scratch(threads);
    for (auto& sc : scratch) {
        sc.mid.resize(static_cast<size_t>(std::max(max_w, max_h)) * kSize);
        sc.small.resize(kPlane);
    }
    // CPU reference plans are built once per image size, like the GPU coefficient tables.
    std::map<std::pair<int, int>, prep::ResizePlan> cpu_plans;
    for (const auto& img : images) {
        auto key = std::make_pair(img.width, img.height);
        if (!cpu_plans.count(key)) cpu_plans.emplace(key, prep::make_plan(img.width, img.height, kSize, kSize));
    }

    // One pass over the test split. synced = attribute time to stages.
    auto pass = [&](bool synced, StageTimes* t) {
        for (int start = 0; start < n_images; start += batch) {
            const int b = std::min(batch, n_images - start);
            auto t_batch = stats::Clock::now();
            double up = 0, pre = 0;
            {
                Range r(mode == "gpu" ? "preprocess_gpu" : "preprocess_cpu");
                if (mode == "gpu") {
                    for (int i = 0; i < b; ++i) {
                        const auto& img = images[start + i];
                        auto t0 = stats::Clock::now();
                        {
                            Range u("upload_raw");
                            gp.upload(pinned[start + i]->data(), img.width, img.height, stream.get());
                            if (synced) stream.sync();
                        }
                        up += stats::ms_since(t0);
                        t0 = stats::Clock::now();
                        {
                            Range k("resize_kernels");
                            gp.resize_normalize(img.width, img.height, d_input.data() + i * 3 * kPlane, stream.get());
                            if (synced) stream.sync();
                        }
                        pre += stats::ms_since(t0);
                    }
                } else {
                    auto t0 = stats::Clock::now();
                    // One image per thread; each thread owns its scratch buffers.
                    #pragma omp parallel for num_threads(threads) schedule(static)
                    for (int i = 0; i < b; ++i) {
                        const auto& img = images[start + i];
                        auto& buf = scratch[omp_get_thread_num()];
                        const auto& plan = cpu_plans.at({img.width, img.height});
                        prep::resize_u8_cpu(plan, img.pixels.data(), buf.mid.data(), buf.small.data());
                        prep::normalize_gray_to_chw_cpu(buf.small.data(), kSize, kSize, h_input.data() + i * 3 * kPlane);
                    }
                    pre += stats::ms_since(t0);
                    t0 = stats::Clock::now();
                    Range u("upload_tensor");
                    gpu::h2d(d_input.data(), h_input.data(), static_cast<size_t>(b) * 3 * kPlane * sizeof(float), stream);
                    if (synced) stream.sync();
                    up += stats::ms_since(t0);
                }
            }
            auto t0 = stats::Clock::now();
            {
                Range r("tensorrt_infer");
                engine.infer(b, kSize, kSize, d_input.data(), d_output.data(), stream.get());
                if (synced) stream.sync();
            }
            double inf = stats::ms_since(t0);
            t0 = stats::Clock::now();
            {
                Range r("download");
                gpu::d2h(h_output.data(), d_output.data(), static_cast<size_t>(b) * classes * sizeof(float), stream);
                stream.sync();
            }
            double down = stats::ms_since(t0);
            double total = stats::ms_since(t_batch);
            std::memcpy(logits.data() + static_cast<size_t>(start) * classes, h_output.data(), static_cast<size_t>(b) * classes * sizeof(float));
            if (t && b == batch) {  // only full batches, so percentiles compare like with like
                if (synced) {
                    t->upload.push_back(up);
                    t->preprocess.push_back(pre);
                    t->infer.push_back(inf);
                    t->download.push_back(down);
                } else {
                    t->end_to_end.push_back(total);
                }
            }
        }
    };

    {
        Range r("warmup");
        pass(true, nullptr);
        pass(false, nullptr);
    }
    StageTimes times;
    for (int r = 0; r < repeats; ++r) pass(true, &times);
    for (int r = 0; r < repeats; ++r) pass(false, &times);

    // Accuracy from the last pass.
    int correct = 0, tp = 0, pos = 0, tn = 0, neg = 0;
    std::vector<int> pred(n_images);
    for (int i = 0; i < n_images; ++i) {
        const float* l = logits.data() + static_cast<size_t>(i) * classes;
        pred[i] = l[1] > l[0] ? 1 : 0;
        int y = images[i].label;
        correct += pred[i] == y;
        if (y == 1) { ++pos; tp += pred[i] == 1; }
        else { ++neg; tn += pred[i] == 0; }
    }

    double ref_max_abs = -1, ref_agree = -1;
    if (a.count("reference")) {
        auto ref = io::json_number_matrix(a.at("reference"), "logits_cpu_fp32");
        auto ref_files = io::json_string_array(a.at("reference"), "files");
        if (ref_files != names) throw std::runtime_error("reference file order differs from split");
        int agree = 0;
        ref_max_abs = 0;
        for (int i = 0; i < n_images; ++i) {
            for (int c = 0; c < classes; ++c)
                ref_max_abs = std::max(ref_max_abs, std::fabs(ref[i][c] - logits[static_cast<size_t>(i) * classes + c]));
            agree += (ref[i][1] > ref[i][0] ? 1 : 0) == pred[i];
        }
        ref_agree = static_cast<double>(agree) / n_images;
    }

    auto e2e = stats::summarize(times.end_to_end);
    double throughput = batch / (e2e.p50 / 1000.0);
    std::printf("\n%s preprocessing, batch %d, %d images, %d repeats\n", mode.c_str(), batch, n_images, repeats);
    std::printf("stage breakdown (each stage synchronised):\n");
    print_summary("upload", times.upload, batch);
    print_summary("preprocess", times.preprocess, batch);
    print_summary("infer", times.infer, batch);
    print_summary("download", times.download, batch);
    std::printf("end to end (one sync per batch):\n");
    print_summary("batch", times.end_to_end, batch);
    std::printf("  throughput   %.1f images/s\n", throughput);
    std::printf("decode (CPU, once): p50 %.1f ms per image\n", stats::summarize(decode_ms).p50);
    std::printf("accuracy %.4f  normal %.4f  tuberculosis %.4f\n", double(correct) / n_images, double(tn) / neg, double(tp) / pos);
    if (ref_agree >= 0)
        std::printf("vs PyTorch CPU FP32 reference: prediction agreement %.4f, max abs logit diff %.4g\n", ref_agree, ref_max_abs);

    if (a.count("json")) {
        std::ofstream o(a.at("json"));
        o << "{\n  \"preprocess\": \"" << mode << "\", \"batch\": " << batch << ", \"images\": " << n_images
          << ", \"repeats\": " << repeats << ",\n"
          << "  \"stages_ms\": {\"upload\": " << json_summary(times.upload) << ", \"preprocess\": " << json_summary(times.preprocess)
          << ", \"infer\": " << json_summary(times.infer) << ", \"download\": " << json_summary(times.download) << "},\n"
          << "  \"end_to_end_ms\": " << json_summary(times.end_to_end) << ",\n"
          << "  \"throughput_images_per_s\": " << throughput << ",\n"
          << "  \"decode_ms_per_image_p50\": " << stats::summarize(decode_ms).p50 << ",\n"
          << "  \"accuracy\": " << double(correct) / n_images << ", \"recall_normal\": " << double(tn) / neg
          << ", \"recall_tuberculosis\": " << double(tp) / pos << ",\n"
          << "  \"reference_prediction_agreement\": " << ref_agree << ", \"reference_max_abs_logit_diff\": " << ref_max_abs << "\n}\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: trt_pipeline build|run [options]");
        std::string cmd = argv[1];
        Args a = parse(argc, argv, 2);
        if (cmd == "build") return cmd_build(a);
        if (cmd == "run") return cmd_run(a);
        throw std::runtime_error("unknown command " + cmd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
