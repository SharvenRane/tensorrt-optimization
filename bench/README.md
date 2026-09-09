# TensorRT precision benchmark: what FP16 and INT8 actually cost

A measured comparison of five inference configurations on the same ResNet50, on real medical
images, on one consumer GPU. Every number below was produced by `benchmark.py` on the hardware
named in it. Nothing here is estimated or copied from a vendor slide.

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB, Blackwell `sm_120` |
| Model | ResNet50, ImageNet initialised, fine tuned to 2 classes |
| Input | 224x224x3, dynamic batch axis |
| Data | NLM Montgomery County chest X-ray set, 138 images, 80 normal and 58 tuberculosis |
| Split | stratified 70/30, seed 0. 96 train, 42 test (18 tuberculosis) |
| Runtime | onnxruntime-gpu 1.29.0 (CUDA 12 build), TensorRT 10.16.1.11, torch 2.11.0+cu128 |
| Timing | median of 50 runs after 10 warmup runs, engine cache pre-warmed |

Montgomery has one image per patient, so an image level split cannot leak a patient across
train and test here. On most radiograph datasets it can and does, and that is the most common
way a benchmark like this ends up reporting numbers that do not survive contact with new data.

INT8 calibration uses the 96 training images only. The test split is never used to calibrate.

## Results

| configuration | b1 ms | b8 ms | b32 ms | b8 img/s | speedup vs CPU | accuracy | normal | TB | agree w/ FP32 | max abs logit delta |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU FP32 | 6.15 | 39.16 | 136.72 | 204 | 1.00x | 0.8571 | 0.9583 | 0.7222 | 1.0000 | 0.00e+00 |
| CUDA FP32 | 1.93 | 4.42 | 17.12 | 1812 | 8.87x | 0.8333 | 0.9167 | 0.7222 | 0.9762 | 2.66e-01 |
| TensorRT FP32 | 1.60 | 2.69 | 9.89 | 2969 | 14.53x | 0.8333 | 0.9167 | 0.7222 | 0.9762 | 2.64e-01 |
| **TensorRT FP16** | **0.76** | **1.13** | 3.77 | **7091** | **34.71x** | 0.8333 | 0.9167 | 0.7222 | 0.9762 | 2.73e-01 |
| TensorRT INT8 | 0.79 | 1.21 | **3.54** | 6601 | 32.31x | 0.8333 | 0.9583 | **0.6667** | 0.9286 | 2.33e+00 |

## What the numbers say

**FP16 is the whole win.** 34.7x over CPU and 3.9x over the CUDA execution provider, for a
maximum logit deviation of 0.27 and zero changed predictions. On this model there is no
argument against it.

**INT8 is a bad trade here, and aggregate accuracy hides it completely.** Overall accuracy is
0.8333 at both FP16 and INT8, identical to three decimal places. Read only that column and you
would ship INT8. The per class split says something different: tuberculosis recall falls from
0.7222 to 0.6667 while normal accuracy rises from 0.9167 to 0.9583. INT8 got better at the
majority class and worse at the class the model exists to detect, and the aggregate number
absorbed the trade without moving.

Agreement with the FP32 baseline drops from 0.9762 to 0.9286, so 3 of 42 predictions flipped,
and the maximum logit deviation grows by an order of magnitude, from 0.27 to 2.33.

**And it bought nothing.** INT8 is *slower* than FP16 at batch 1 and batch 8 on this GPU, and
only 6% faster at batch 32. You would be paying real minority class recall for a speedup that
does not exist below batch 32.

**"FP32" is not FP32 on a modern NVIDIA GPU.** CPU FP32 scores 0.8571 and every GPU
configuration scores 0.8333, including the ones asking for full precision. One test image
flips the moment the work moves to the GPU, and the FP32 logit deviation of 0.264 is far too
large for IEEE FP32 arithmetic. This is TF32, which PyTorch and TensorRT enable by default for
convolutions on Ampere and later. If your acceptance test compares GPU output against a CPU
reference at a tight tolerance, it will fail for this reason and not because anything is wrong.

## The part that took longest, and none of it raised an exception

`ort.get_available_providers()` listed `TensorrtExecutionProvider` through four consecutive
failures. It reports what was compiled in, never what will load. The only honest signal is
`session.get_providers()[0]` after construction, and noticing that a session which "builds" in
0.0 seconds has built no engine. Three separate configurations ran every op on CPU while
reporting TensorRT as available.

1. **PyPI `onnxruntime-gpu` 1.27 and later are built against CUDA 13.** With a CUDA 12 torch
   install the CUDA provider is dropped silently, with no error even at
   `set_default_logger_severity(0)`. Install from the CUDA 12 index instead.
2. **`nvidia-*-cu13` wheels do not build on Windows**, so chasing CUDA 13 is a dead end.
3. **ORT 1.29's TensorRT provider dlopens `nvinfer_10.dll`,** so TensorRT 11 cannot work no
   matter what is on PATH. Found by scanning the provider DLL for its imports rather than
   guessing a fourth time.
4. **`tensorrt_libs/` is on no search path,** so even the correct version stays unusable until
   `os.add_dll_directory` runs before `import onnxruntime`.

INT8 added two more, both of which failed loudly and correctly. ORT will not calibrate for you,
so `trt_int8_enable` without a table is a hard error rather than a quietly uncalibrated engine.
And `trt_int8_use_native_calibration_table=True` means a table TensorRT itself wrote; passing
ONNX Runtime's flatbuffers table under that flag is rejected.

## Reproduce

```bash
python bench/train_export.py      # fine tune, export ONNX, write split.json
python bench/calibrate_int8.py    # write the INT8 calibration table from the train split
python bench/benchmark.py         # all five configurations, writes results.json + table
```

Set `PYTHONUTF8=1` on Windows or `torch.onnx.export` dies on a `UnicodeEncodeError` printing a
checkmark to a cp1252 console, after the export has already succeeded.

## Limits of this benchmark

42 test images is a small evaluation set and the per class figures move by one image at a time,
so treat the INT8 direction as the finding and not its exact magnitude. One architecture, one
input size, one GPU. The point is the method and the shape of the tradeoff, not a universal
claim about INT8.
