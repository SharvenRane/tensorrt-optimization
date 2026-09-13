// GPU preprocessing: Pillow compatible antialiased resize plus ImageNet normalisation,
// written as CUDA kernels.
//
// The horizontal kernel runs on the full resolution radiograph (4892 x 4020 becomes a
// rows x 224 intermediate). The second kernel fuses the vertical pass with float conversion
// and normalisation, writing straight into a slot of the batched NCHW tensor TensorRT reads,
// so the resized uint8 image never exists as a separate buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>

#include <cuda_runtime_api.h>

#include "resample.h"

namespace prep {

// Device side copy of a ResizePlan's coefficient tables, uploaded once per input size.
struct DevicePlan {
    ResizePlan host;
    int32_t* h_bounds = nullptr;
    int32_t* h_weights = nullptr;
    int32_t* v_bounds = nullptr;
    int32_t* v_weights = nullptr;
    DevicePlan() = default;
    DevicePlan(const DevicePlan&) = delete;
    DevicePlan& operator=(const DevicePlan&) = delete;
    ~DevicePlan();
};

class GpuPreprocessor {
public:
    GpuPreprocessor(int out_w, int out_h, int max_in_w, int max_in_h);
    ~GpuPreprocessor();
    GpuPreprocessor(const GpuPreprocessor&) = delete;
    GpuPreprocessor& operator=(const GpuPreprocessor&) = delete;

    // Copy a grayscale image from pinned host memory into the device staging buffer.
    void upload(const uint8_t* host_img, int in_w, int in_h, cudaStream_t stream);

    // Resize and normalise the staged image into dst_chw, a device pointer to
    // 3 x out_h x out_w float32. Asynchronous on stream.
    void resize_normalize(int in_w, int in_h, float* dst_chw, cudaStream_t stream);

    // upload followed by resize_normalize.
    void run(const uint8_t* host_img, int in_w, int in_h, float* dst_chw, cudaStream_t stream);

    // Same kernels, but leaves the resized uint8 image in dst_u8 (device), for exactness tests.
    void resize_only(const uint8_t* host_img, int in_w, int in_h, uint8_t* dst_u8, cudaStream_t stream);

private:
    const DevicePlan& plan_for(int in_w, int in_h);
    void horizontal(const DevicePlan& p, cudaStream_t stream);

    int out_w_, out_h_;
    size_t max_in_bytes_;
    uint8_t* d_src_ = nullptr;
    uint8_t* d_mid_ = nullptr;
    std::map<std::pair<int, int>, std::unique_ptr<DevicePlan>> plans_;
};

}  // namespace prep
