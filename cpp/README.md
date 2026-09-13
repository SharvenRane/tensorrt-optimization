# C++ TensorRT pipeline with CUDA preprocessing

The Python benchmark in `bench/` answers what TensorRT precision costs. This directory answers
what a deployed service actually spends its time on. It is the same ResNet50 and the same 42 test
radiographs, run end to end in C++:

1. decode the PNG on the CPU
2. resize and normalise it, either with a C++ reference implementation or with custom CUDA kernels
3. run a TensorRT engine built from the ONNX model with the TensorRT C++ API
4. copy the logits back

Every stage is wrapped in an NVTX range, so the same binary can be traced with Nsight Systems.

![Per image latency by stage](results/stage_breakdown.png)

## The CUDA kernels reproduce Pillow exactly

The model was trained on torchvision's `Resize`, and on a PIL image that is Pillow's
`Image.resize(BILINEAR)`. Pillow's resize is not textbook bilinear interpolation. When
downscaling it widens the triangle filter by the scale factor, which is an antialiasing filter
about 44 taps wide for a 4892 pixel radiograph going to 224. It runs two separable passes and
does its arithmetic in 22 bit fixed point with a uint8 image between the passes. A GPU resize that
is only approximately right feeds the network pixels it never saw in training.

So `src/resample.cpp` computes Pillow's coefficient tables and fixed point rounding, and
`src/preprocess_cuda.cu` runs them as two kernels:

* `horizontal_kernel` runs over the full resolution image into a rows x 224 intermediate
* `vertical_normalize_kernel` fuses the vertical pass, the float conversion and the ImageNet
  normalisation, writing straight into the batched NCHW tensor TensorRT reads

`tests/test_preprocess.cpp` checks both paths:

| check | result |
|---|---|
| GPU kernels vs C++ reference, 7 random images from 3x900 to 4892x4020 | 0 pixel mismatches, float difference 0 |
| C++ reference vs Pillow, 42 test radiographs | 0 of 2,107,392 pixels differ |
| CUDA kernels vs Pillow, 42 test radiographs | 0 of 2,107,392 pixels differ |
| CUDA tensor vs the full torchvision eval transform | max abs difference 0 |

The Python side of that comparison comes from `tools/dump_reference.py`. The test is sensitive
enough to matter: dropping the half unit rounding when coefficients are converted to fixed point
changes 1,872 of those 2,107,392 pixels and fails all four Pillow and torchvision checks.

## Results

RTX 5070 Ti, Ryzen 9 9900X, WSL2 Ubuntu 26.04, TensorRT 10.16.1, CUDA 13.3. Per image
milliseconds are the median of each stage over 20 passes of the test split. Each stage is
synchronised on its own, so its time belongs to it. Throughput comes from separate passes with one
synchronisation per batch.

| engine | preprocessing | batch | upload | preprocess | infer | end to end | throughput |
|---|---|---|---|---|---|---|---|
| FP16 | CUDA kernels | 32 | 0.400 | 0.107 | 0.099 | **0.579 ms** | **1726 img/s** |
| FP16 | CPU, 8 threads | 32 | 0.015 | 1.342 | 0.132 | 1.474 ms | 678 img/s |
| FP16 | CPU, 1 thread | 32 | 0.017 | 7.418 | 0.136 | 7.756 ms | 129 img/s |
| FP16 | CUDA kernels | 8 | 0.398 | 0.102 | 0.132 | 0.630 ms | 1587 img/s |
| FP16 | CPU, 8 threads | 8 | 0.027 | 1.642 | 0.154 | 1.921 ms | 521 img/s |
| FP32 | CUDA kernels | 32 | 0.419 | 0.134 | 0.364 | 0.872 ms | 1147 img/s |
| FP32 | CUDA kernels | 8 | 0.406 | 0.112 | 0.430 | 0.930 ms | 1075 img/s |

Accuracy is identical across preprocessing modes, as the exactness tests require:

| engine | accuracy | normal | tuberculosis | agreement with PyTorch CPU FP32 | max abs logit difference |
|---|---|---|---|---|---|
| FP32, TF32 off | 0.8571 | 0.9583 | 0.7222 | 1.0000 | 6.5e-05 |
| FP16 | 0.8333 | 0.9167 | 0.7222 | 0.9762 | 0.261 |

Every configuration is in `results/`, including batch 1 and single threaded batch 8.

## What the numbers say

**Preprocessing, not the model, was the bottleneck.** With TensorRT FP16 the network takes about
0.1 ms per image. Resizing a 4892 x 4020 radiograph on one CPU core takes 7.4 ms, 75 times longer.
Eight threads bring that to 1.3 ms, which is still 13 times the inference cost.

**The CUDA kernels take resizing to 0.107 ms, and the bottleneck moves to PCIe.** Copying a 20 MB
full resolution radiograph to the GPU now costs 0.40 ms, 69% of the GPU pipeline. The next
optimisation this profile points at is not a faster kernel. It is decoding on the GPU, or copying
a smaller image.

**Disabling TF32 makes GPU FP32 match the CPU.** The Python benchmark found every GPU FP32
configuration scoring 0.8333 against 0.8571 on CPU, and attributed it to TF32. The FP32 engine here
is built with `kTF32` cleared and agrees with PyTorch CPU FP32 on all 42 predictions, to within
6.5e-05 in the logits. That confirms the attribution.

**FP16 is the same trade in C++ as in Python.** One of 42 predictions flips and tuberculosis
recall is unchanged.

## Nsight Systems

`profiling/` holds both traces (`*.nsys-rep`, open in the Nsight Systems GUI) and CSV summaries
exported with `nsys stats`. FP16 engine, batch 8, 5 passes, recorded with a cleared environment:

| from `gpu_prep` | value |
|---|---|
| `horizontal_kernel`, median per image | 52 us |
| `vertical_normalize_kernel`, median per image | 4.2 us |
| host to device copies, median per image | 372 us |
| all host to device copy time vs all GPU kernel time | 202 ms vs 82 ms |

`horizontal_kernel` is the single most expensive GPU kernel in the run, ahead of every TensorRT
convolution, because it touches all 20 million source pixels. The vertical pass works on an image
already about 20 times narrower and costs a tenth as much. In the CPU trace the `preprocess_cpu`
range accounts for 58% of all NVTX range time.

TensorRT compiles this ResNet50 into a single Myelin foreign node (`input_cast...logits_castOut`),
and its FP16 convolutions appear as `sm80_xmma_fprop_implicit_gemm` kernels.

## Build

Needs CUDA 12.x or 13.x, TensorRT 10.x headers and libraries, CMake 3.24 or newer, and a C++17
compiler.

```bash
cmake -S cpp -B build -DTENSORRT_INCLUDE_DIR=/path/to/TensorRT/include -DTENSORRT_LIB_DIR=/path/to/TensorRT/lib
cmake --build build -j
export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH

python cpp/tools/dump_reference.py --data <MontgomerySet/CXR_png>   # Pillow and torchvision reference
./build/test_preprocess cpp/reference <MontgomerySet/CXR_png>

./build/trt_pipeline build --onnx bench/artifacts/resnet50_montgomery.onnx --plan resnet50_fp16.plan --precision fp16
./build/trt_pipeline run --plan resnet50_fp16.plan --images <MontgomerySet/CXR_png> \
    --split bench/artifacts/split.json --reference cpp/reference/reference.json \
    --preprocess gpu --batch 32 --json results/run.json
nsys profile -t cuda,nvtx,osrt -o gpu_prep ./build/trt_pipeline run ...
```

`CMAKE_CUDA_ARCHITECTURES` defaults to 120 (RTX 50 series); pass your GPU's compute capability
otherwise.

## Things that broke, so you do not have to find them

* **CUDA 12.9 fails CMake's CUDA compiler check on Ubuntu 26.04.** glibc 2.43 declares `rsqrtf` and related
  functions with a `noexcept` specification that conflicts with CUDA 12.9's `crt/math_functions.h`,
  and the CMake compiler check fails before any project code is compiled. CUDA 13.3 builds cleanly.
* **The TensorRT 10.x C++ API deprecates `BuilderFlag::kFP16`** in favour of strongly typed
  networks. It still works and is used here, because it is the direct equivalent of the Python
  benchmark's FP16 setting.
* **TensorRT's own `cudaStream_t` is an opaque struct pointer.** Pass the CUDA runtime's stream
  type through, not `void*`, or `enqueueV3` will not compile.

## Limits

42 test images, one model, one machine. The machine was shared with other work during these runs,
and the CPU paths are the noisiest numbers here: in repeated runs 8 thread batch 8 throughput
ranged from 354 to 891 img/s while the GPU path stayed between 1370 and 1597 img/s. Batch 1 GPU
timings vary the most in relative terms, because they are dominated by fixed per call overhead.
PNG decoding with `stb_image`, around 100 ms per radiograph on one core, is excluded from every
stage above and would dominate a real service that decodes on the fly.
