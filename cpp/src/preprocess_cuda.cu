#include "preprocess_cuda.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "gpu.h"

namespace prep {

namespace {

constexpr int kBlock = 16;

inline dim3 grid(int w, int h) { return dim3((w + kBlock - 1) / kBlock, (h + kBlock - 1) / kBlock); }

__device__ inline uint8_t clip8_dev(int v) {
    int s = v >> kPrecisionBits;
    return static_cast<uint8_t>(s < 0 ? 0 : (s > 255 ? 255 : s));
}

// Horizontal pass: rows [row_first, row_first + mid_h) of src (in_h x in_w) -> mid (mid_h x out_w).
__global__ void horizontal_kernel(const uint8_t* src, uint8_t* mid, const int32_t* bounds,
                                  const int32_t* weights, int in_w, int row_first, int mid_h,
                                  int out_w, int ksize) {
    int xx = blockIdx.x * blockDim.x + threadIdx.x;
    int yy = blockIdx.y * blockDim.y + threadIdx.y;
    if (xx >= out_w || yy >= mid_h) return;
    const uint8_t* row = src + static_cast<size_t>(yy + row_first) * in_w;
    int xmin = bounds[2 * xx];
    int xmax = bounds[2 * xx + 1];
    const int32_t* k = weights + static_cast<size_t>(xx) * ksize;
    int ss = 1 << (kPrecisionBits - 1);
    for (int x = 0; x < xmax; ++x) ss += row[x + xmin] * k[x];
    mid[static_cast<size_t>(yy) * out_w + xx] = clip8_dev(ss);
}

// Vertical pass fused with uint8 to float, /255 and per channel ImageNet normalisation.
__global__ void vertical_normalize_kernel(const uint8_t* mid, float* dst, const int32_t* bounds,
                                          const int32_t* weights, int out_w, int out_h, int ksize,
                                          float m0, float m1, float m2, float s0, float s1, float s2) {
    int xx = blockIdx.x * blockDim.x + threadIdx.x;
    int yy = blockIdx.y * blockDim.y + threadIdx.y;
    if (xx >= out_w || yy >= out_h) return;
    int ymin = bounds[2 * yy];
    int ymax = bounds[2 * yy + 1];
    const int32_t* k = weights + static_cast<size_t>(yy) * ksize;
    int ss = 1 << (kPrecisionBits - 1);
    for (int y = 0; y < ymax; ++y) ss += mid[static_cast<size_t>(y + ymin) * out_w + xx] * k[y];
    float v = static_cast<float>(clip8_dev(ss)) / 255.0f;
    size_t plane = static_cast<size_t>(out_w) * out_h;
    size_t i = static_cast<size_t>(yy) * out_w + xx;
    dst[i] = (v - m0) / s0;
    dst[plane + i] = (v - m1) / s1;
    dst[2 * plane + i] = (v - m2) / s2;
}

// Vertical pass only, used by the exactness tests against Pillow.
__global__ void vertical_kernel(const uint8_t* mid, uint8_t* dst, const int32_t* bounds,
                                const int32_t* weights, int out_w, int out_h, int ksize) {
    int xx = blockIdx.x * blockDim.x + threadIdx.x;
    int yy = blockIdx.y * blockDim.y + threadIdx.y;
    if (xx >= out_w || yy >= out_h) return;
    int ymin = bounds[2 * yy];
    int ymax = bounds[2 * yy + 1];
    const int32_t* k = weights + static_cast<size_t>(yy) * ksize;
    int ss = 1 << (kPrecisionBits - 1);
    for (int y = 0; y < ymax; ++y) ss += mid[static_cast<size_t>(y + ymin) * out_w + xx] * k[y];
    dst[static_cast<size_t>(yy) * out_w + xx] = clip8_dev(ss);
}

int32_t* upload_i32(const std::vector<int32_t>& v) {
    void* p = nullptr;
    gpu::check(cudaMalloc(&p, v.size() * sizeof(int32_t)), "cudaMalloc coeffs");
    gpu::check(cudaMemcpy(p, v.data(), v.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
               "upload coeffs");
    return static_cast<int32_t*>(p);
}

inline void check_launch(const char* what) { gpu::check(cudaGetLastError(), what); }

}  // namespace

DevicePlan::~DevicePlan() {
    cudaFree(h_bounds);
    cudaFree(h_weights);
    cudaFree(v_bounds);
    cudaFree(v_weights);
}

GpuPreprocessor::GpuPreprocessor(int out_w, int out_h, int max_in_w, int max_in_h)
    : out_w_(out_w), out_h_(out_h),
      max_in_bytes_(static_cast<size_t>(std::max(max_in_w, max_in_h)) * std::max(max_in_w, max_in_h)) {
    // Sized for either orientation of the largest image; the intermediate never has more
    // rows than the source.
    void* p = nullptr;
    gpu::check(cudaMalloc(&p, max_in_bytes_), "cudaMalloc src");
    d_src_ = static_cast<uint8_t*>(p);
    gpu::check(cudaMalloc(&p, static_cast<size_t>(std::max(max_in_w, max_in_h)) * out_w_), "cudaMalloc mid");
    d_mid_ = static_cast<uint8_t*>(p);
}

GpuPreprocessor::~GpuPreprocessor() {
    for (auto& kv : plans_) kv.second.reset();
    cudaFree(d_src_);
    cudaFree(d_mid_);
}

const DevicePlan& GpuPreprocessor::plan_for(int in_w, int in_h) {
    auto key = std::make_pair(in_w, in_h);
    auto it = plans_.find(key);
    if (it != plans_.end()) return *it->second;
    auto dp = std::make_unique<DevicePlan>();
    dp->host = make_plan(in_w, in_h, out_w_, out_h_);
    dp->h_bounds = upload_i32(dp->host.horiz.bounds);
    dp->h_weights = upload_i32(dp->host.horiz.weights);
    dp->v_bounds = upload_i32(dp->host.vert.bounds);
    dp->v_weights = upload_i32(dp->host.vert.weights);
    const DevicePlan& ref = *dp;
    plans_.emplace(key, std::move(dp));
    return ref;
}

void GpuPreprocessor::upload(const uint8_t* host_img, int in_w, int in_h, cudaStream_t stream) {
    size_t bytes = static_cast<size_t>(in_w) * in_h;
    if (bytes > max_in_bytes_) throw std::runtime_error("image larger than preprocessor buffer");
    plan_for(in_w, in_h);  // coefficient upload happens once per image size, outside the hot path
    gpu::check(cudaMemcpyAsync(d_src_, host_img, bytes, cudaMemcpyHostToDevice, stream), "upload image");
}

void GpuPreprocessor::horizontal(const DevicePlan& p, cudaStream_t stream) {
    const auto& h = p.host;
    horizontal_kernel<<<grid(h.out_w, h.mid_h), dim3(kBlock, kBlock), 0, stream>>>(
        d_src_, d_mid_, p.h_bounds, p.h_weights, h.in_w, h.row_first, h.mid_h, h.out_w, h.horiz.ksize);
    check_launch("horizontal_kernel");
}

void GpuPreprocessor::resize_normalize(int in_w, int in_h, float* dst_chw, cudaStream_t stream) {
    const DevicePlan& p = plan_for(in_w, in_h);
    horizontal(p, stream);
    const auto& h = p.host;
    vertical_normalize_kernel<<<grid(h.out_w, h.out_h), dim3(kBlock, kBlock), 0, stream>>>(
        d_mid_, dst_chw, p.v_bounds, p.v_weights, h.out_w, h.out_h, h.vert.ksize,
        kMean[0], kMean[1], kMean[2], kStd[0], kStd[1], kStd[2]);
    check_launch("vertical_normalize_kernel");
}

void GpuPreprocessor::run(const uint8_t* host_img, int in_w, int in_h, float* dst_chw,
                          cudaStream_t stream) {
    upload(host_img, in_w, in_h, stream);
    resize_normalize(in_w, in_h, dst_chw, stream);
}

void GpuPreprocessor::resize_only(const uint8_t* host_img, int in_w, int in_h, uint8_t* dst_u8,
                                  cudaStream_t stream) {
    upload(host_img, in_w, in_h, stream);
    const DevicePlan& p = plan_for(in_w, in_h);
    horizontal(p, stream);
    const auto& h = p.host;
    vertical_kernel<<<grid(h.out_w, h.out_h), dim3(kBlock, kBlock), 0, stream>>>(
        d_mid_, dst_u8, p.v_bounds, p.v_weights, h.out_w, h.out_h, h.vert.ksize);
    check_launch("vertical_kernel");
}

}  // namespace prep
