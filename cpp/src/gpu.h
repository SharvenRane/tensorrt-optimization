// Minimal RAII helpers over the CUDA runtime: device buffers, pinned host buffers, a stream.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>

namespace gpu {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        void* p = nullptr;
        check(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
        ptr_ = static_cast<T*>(p);
    }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const { return ptr_; }
    size_t size() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_;
};

// Page locked host memory, so asynchronous copies are genuinely asynchronous.
template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t count) : count_(count) {
        void* p = nullptr;
        check(cudaMallocHost(&p, count * sizeof(T)), "cudaMallocHost");
        ptr_ = static_cast<T*>(p);
    }
    ~PinnedBuffer() { cudaFreeHost(ptr_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T* data() const { return ptr_; }
    size_t size() const { return count_; }
    T& operator[](size_t i) { return ptr_[i]; }

private:
    T* ptr_ = nullptr;
    size_t count_;
};

class Stream {
public:
    Stream() { check(cudaStreamCreate(&s_), "cudaStreamCreate"); }
    ~Stream() { cudaStreamDestroy(s_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return s_; }
    void sync() const { check(cudaStreamSynchronize(s_), "cudaStreamSynchronize"); }

private:
    cudaStream_t s_ = nullptr;
};

inline void h2d(void* dst, const void* src, size_t bytes, const Stream& s) {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s.get()), "h2d");
}

inline void d2h(void* dst, const void* src, size_t bytes, const Stream& s) {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s.get()), "d2h");
}

}  // namespace gpu
