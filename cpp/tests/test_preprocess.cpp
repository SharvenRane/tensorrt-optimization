// Exactness tests for the preprocessing path.
//
// 1. GPU kernels against the C++ reference on random images of awkward sizes: the resized
//    uint8 image must be bit identical, and the normalised float tensor must match exactly.
// 2. Both against Python when a reference directory is given (cpp/tools/dump_reference.py):
//    uint8 against Pillow's resize, float against torchvision's full eval transform.
//
//   test_preprocess                                  random images only
//   test_preprocess <reference_dir> <images_dir>     plus the Pillow and torchvision check
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "gpu.h"
#include "image_io.h"
#include "preprocess_cuda.h"
#include "resample.h"

namespace {

constexpr int kOut = 224;
int failures = 0;

void expect(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Result {
    size_t u8_mismatch = 0;
    double f32_max_abs = 0.0;
};

Result compare_gpu_cpu(const std::vector<uint8_t>& img, int w, int h, prep::GpuPreprocessor& gp,
                       const gpu::Stream& s) {
    const size_t plane = static_cast<size_t>(kOut) * kOut;
    prep::ResizePlan plan = prep::make_plan(w, h, kOut, kOut);
    std::vector<uint8_t> mid(static_cast<size_t>(plan.mid_h) * kOut), cpu_u8(plane);
    prep::resize_u8_cpu(plan, img.data(), mid.data(), cpu_u8.data());
    std::vector<float> cpu_f(3 * plane);
    prep::normalize_gray_to_chw_cpu(cpu_u8.data(), kOut, kOut, cpu_f.data());

    gpu::PinnedBuffer<uint8_t> pinned(img.size());
    std::memcpy(pinned.data(), img.data(), img.size());
    gpu::DeviceBuffer<uint8_t> d_u8(plane);
    gpu::DeviceBuffer<float> d_f(3 * plane);
    gpu::PinnedBuffer<uint8_t> gpu_u8(plane);
    gpu::PinnedBuffer<float> gpu_f(3 * plane);
    gp.resize_only(pinned.data(), w, h, d_u8.data(), s.get());
    gpu::d2h(gpu_u8.data(), d_u8.data(), plane, s);
    gp.run(pinned.data(), w, h, d_f.data(), s.get());
    gpu::d2h(gpu_f.data(), d_f.data(), 3 * plane * sizeof(float), s);
    s.sync();

    Result r;
    for (size_t i = 0; i < plane; ++i) r.u8_mismatch += gpu_u8[i] != cpu_u8[i];
    for (size_t i = 0; i < 3 * plane; ++i)
        r.f32_max_abs = std::max(r.f32_max_abs, static_cast<double>(std::fabs(gpu_f[i] - cpu_f[i])));
    return r;
}

void random_images() {
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> px(0, 255);
    // downscale, upscale, identity, extreme aspect ratios, and the real radiograph sizes
    const int sizes[][2] = {{4892, 4020}, {4020, 4892}, {224, 224}, {100, 80}, {1001, 37}, {3, 900}, {513, 2049}};
    prep::GpuPreprocessor gp(kOut, kOut, 4892, 4892);
    gpu::Stream s;
    for (const auto& sz : sizes) {
        int w = sz[0], h = sz[1];
        std::vector<uint8_t> img(static_cast<size_t>(w) * h);
        // smooth gradient plus noise, so both interior and saturated values are exercised
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                img[static_cast<size_t>(y) * w + x] =
                    static_cast<uint8_t>(std::min(255, (x * 255 / std::max(1, w - 1) + px(rng)) / 2 + (y % 7 == 0 ? 128 : 0)));
        Result r = compare_gpu_cpu(img, w, h, gp, s);
        char buf[160];
        std::snprintf(buf, sizeof buf, "random %dx%d: GPU vs CPU uint8 mismatches=%zu, float max abs diff=%.3g",
                      w, h, r.u8_mismatch, r.f32_max_abs);
        expect(r.u8_mismatch == 0 && r.f32_max_abs == 0.0, buf);
    }
}

std::vector<char> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void against_python(const std::string& ref_dir, const std::string& img_dir) {
    auto files = io::json_string_array(ref_dir + "/reference.json", "files");
    auto ref_u8 = read_all(ref_dir + "/resized_u8.bin");
    auto ref_f = read_all(ref_dir + "/inputs_f32.bin");
    const size_t plane = static_cast<size_t>(kOut) * kOut;
    expect(ref_u8.size() == files.size() * plane, "reference uint8 size matches file list");
    expect(ref_f.size() == files.size() * 3 * plane * sizeof(float), "reference float size matches file list");

    prep::GpuPreprocessor gp(kOut, kOut, 4892, 4892);
    gpu::Stream s;
    gpu::DeviceBuffer<uint8_t> d_u8(plane);
    gpu::DeviceBuffer<float> d_f(3 * plane);
    gpu::PinnedBuffer<uint8_t> out_u8(plane);
    gpu::PinnedBuffer<float> out_f(3 * plane);

    size_t cpu_px_mismatch = 0, gpu_px_mismatch = 0;
    double cpu_f_max = 0, gpu_f_max = 0;
    for (size_t n = 0; n < files.size(); ++n) {
        io::GrayImage img = io::load_gray_png(img_dir + "/" + files[n]);
        const uint8_t* pil = reinterpret_cast<const uint8_t*>(ref_u8.data()) + n * plane;
        const float* tv = reinterpret_cast<const float*>(static_cast<void*>(ref_f.data())) + n * 3 * plane;

        prep::ResizePlan plan = prep::make_plan(img.width, img.height, kOut, kOut);
        std::vector<uint8_t> mid(static_cast<size_t>(plan.mid_h) * kOut), cpu_u8(plane);
        std::vector<float> cpu_f(3 * plane);
        prep::resize_u8_cpu(plan, img.pixels.data(), mid.data(), cpu_u8.data());
        prep::normalize_gray_to_chw_cpu(cpu_u8.data(), kOut, kOut, cpu_f.data());

        gpu::PinnedBuffer<uint8_t> pinned(img.pixels.size());
        std::memcpy(pinned.data(), img.pixels.data(), img.pixels.size());
        gp.resize_only(pinned.data(), img.width, img.height, d_u8.data(), s.get());
        gpu::d2h(out_u8.data(), d_u8.data(), plane, s);
        gp.run(pinned.data(), img.width, img.height, d_f.data(), s.get());
        gpu::d2h(out_f.data(), d_f.data(), 3 * plane * sizeof(float), s);
        s.sync();

        for (size_t i = 0; i < plane; ++i) {
            cpu_px_mismatch += cpu_u8[i] != pil[i];
            gpu_px_mismatch += out_u8[i] != pil[i];
        }
        for (size_t i = 0; i < 3 * plane; ++i) {
            cpu_f_max = std::max(cpu_f_max, static_cast<double>(std::fabs(cpu_f[i] - tv[i])));
            gpu_f_max = std::max(gpu_f_max, static_cast<double>(std::fabs(out_f[i] - tv[i])));
        }
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "%zu radiographs: CPU resize vs Pillow, %zu of %zu pixels differ",
                  files.size(), cpu_px_mismatch, files.size() * plane);
    expect(cpu_px_mismatch == 0, buf);
    std::snprintf(buf, sizeof buf, "%zu radiographs: GPU resize vs Pillow, %zu of %zu pixels differ",
                  files.size(), gpu_px_mismatch, files.size() * plane);
    expect(gpu_px_mismatch == 0, buf);
    std::snprintf(buf, sizeof buf, "CPU tensor vs torchvision transform: max abs diff %.3g", cpu_f_max);
    expect(cpu_f_max == 0.0, buf);
    std::snprintf(buf, sizeof buf, "GPU tensor vs torchvision transform: max abs diff %.3g", gpu_f_max);
    expect(gpu_f_max == 0.0, buf);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        random_images();
        if (argc >= 3) against_python(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::printf("[FAIL] exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
