"""Measure what each precision actually costs, on real hardware.

Five configurations against the same ONNX graph: CPU, CUDA, and TensorRT at FP32, FP16 and
INT8. Latency is measured at three batch sizes. Accuracy is measured against ground truth
AND against the FP32 baseline's own predictions, because those answer different questions.
Accuracy against labels tells you whether the model is good. Agreement with FP32 tells you
what quantization cost you, which is the only thing this benchmark is entitled to claim.

INT8 calibration uses the 96 training images. It never sees the test split.
"""
import os, sys, json, time, site, statistics
from pathlib import Path

# ORT's TRT provider dlopens nvinfer_10.dll by name; the pip wheel puts it somewhere no
# search path covers. Without this the EP reports "available" and silently runs on CPU.
for sp in site.getsitepackages():
    d = os.path.join(sp, "tensorrt_libs")
    if os.path.isdir(d):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        break

import numpy as np
import onnxruntime as ort
from PIL import Image

ort.preload_dlls()

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ONNX = ART / "resnet50_montgomery.onnx"
DATA = Path(r"C:\Users\sharv\data\medical-image-segmentation\MontgomerySet\CXR_png")
CACHE = ART / "trt_cache"; CACHE.mkdir(parents=True, exist_ok=True)
SIZE = 224
BATCHES = [1, 8, 32]
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def load(names):
    out = []
    for n in names:
        img = Image.open(DATA / n).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
        out.append((a - MEAN) / STD)
    return np.stack(out)


def trt_opts(**extra):
    o = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(CACHE),
        "trt_timing_cache_enable": True,
        # the graph has a dynamic batch axis, so TRT needs an explicit shape range
        "trt_profile_min_shapes": f"input:1x3x{SIZE}x{SIZE}",
        "trt_profile_max_shapes": f"input:{max(BATCHES)}x3x{SIZE}x{SIZE}",
        "trt_profile_opt_shapes": f"input:8x3x{SIZE}x{SIZE}",
    }
    o.update(extra)
    return o


def make_session(providers, label):
    t0 = time.perf_counter()
    try:
        s = ort.InferenceSession(str(ONNX), providers=providers)
    except Exception as e:
        print(f"  {label}: SESSION FAILED  {type(e).__name__}: {str(e)[:160]}")
        return None, 0.0
    build = time.perf_counter() - t0
    got = s.get_providers()[0]
    want = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if got != want:
        print(f"  {label}: FELL BACK to {got}, refusing to report it as {want}")
        return None, build
    return s, build


def latency(sess, bs, iters=50, warmup=10):
    x = np.random.randn(bs, 3, SIZE, SIZE).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), statistics.stdev(ts) if len(ts) > 1 else 0.0


def predict(sess, X, bs=8):
    out = []
    for i in range(0, len(X), bs):
        chunk = X[i:i + bs]
        out.append(sess.run(None, {"input": chunk})[0])
    return np.concatenate(out)


def main():
    meta = json.loads((ART / "split.json").read_text())
    test_files, train_files = meta["test_files"], meta["train_files"]
    y = np.array([int(Path(f).stem[-1]) for f in test_files])
    Xte = load(test_files)
    Xcal = load(train_files)
    print(f"test {len(Xte)} images ({int(y.sum())} tuberculosis, {int((y==0).sum())} normal)")
    print(f"calibration {len(Xcal)} images, training split only\n")

    configs = [
        ("CPU FP32", ["CPUExecutionProvider"]),
        ("CUDA FP32", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        ("TensorRT FP32", [("TensorrtExecutionProvider", trt_opts()), "CUDAExecutionProvider", "CPUExecutionProvider"]),
        ("TensorRT FP16", [("TensorrtExecutionProvider", trt_opts(trt_fp16_enable=True)), "CUDAExecutionProvider", "CPUExecutionProvider"]),
        ("TensorRT INT8", [("TensorrtExecutionProvider", trt_opts(
            trt_int8_enable=True, trt_fp16_enable=True,
            # False means "read ONNX Runtime's flatbuffers table". True would mean a table
            # TensorRT itself wrote, and passing ours under that flag is rejected outright.
            trt_int8_use_native_calibration_table=False,
            trt_int8_calibration_table_name="calib.flatbuffers")),
            "CUDAExecutionProvider", "CPUExecutionProvider"]),
    ]

    results, baseline_pred, baseline_logits = [], None, None
    for label, providers in configs:
        print(f"--- {label} ---")
        sess, build = make_session(providers, label)
        if sess is None:
            results.append({"label": label, "failed": True}); print()
            continue
        if "INT8" in label:
            print("  running calibration data through the engine...")
            predict(sess, Xcal)

        lat = {}
        for bs in BATCHES:
            med, sd = latency(sess, bs)
            lat[bs] = med
            print(f"  batch {bs:2d}: {med:7.3f} ms  (sd {sd:.3f})  {bs/med*1000:8.1f} img/s")

        logits = predict(sess, Xte)
        pred = logits.argmax(1)
        acc = float((pred == y).mean())
        acc_n = float((pred[y == 0] == 0).mean())
        acc_p = float((pred[y == 1] == 1).mean())
        if baseline_pred is None:
            baseline_pred, baseline_logits = pred, logits
            agree, maxdev = 1.0, 0.0
        else:
            agree = float((pred == baseline_pred).mean())
            maxdev = float(np.abs(logits - baseline_logits).max())
        print(f"  build {build:.1f}s | acc {acc:.4f} (normal {acc_n:.4f}, TB {acc_p:.4f})"
              f" | agree w/ CPU FP32 {agree:.4f} | max|dlogit| {maxdev:.2e}\n")
        results.append(dict(label=label, build=build, lat=lat, acc=acc, acc_normal=acc_n,
                            acc_tb=acc_p, agreement=agree, max_logit_dev=maxdev, failed=False))

    (ART / "results.json").write_text(json.dumps(results, indent=2))
    write_table(results)


def write_table(results):
    ok = [r for r in results if not r.get("failed")]
    base = next((r for r in ok if r["label"] == "CPU FP32"), None)
    lines = ["| configuration | b1 ms | b8 ms | b32 ms | b8 img/s | speedup vs CPU | accuracy | normal | TB | agree w/ FP32 | max abs logit delta |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ok:
        sp = f"{base['lat'][8]/r['lat'][8]:.2f}x" if base else "n/a"
        lines.append(
            f"| {r['label']} | {r['lat'][1]:.2f} | {r['lat'][8]:.2f} | {r['lat'][32]:.2f} | "
            f"{8/r['lat'][8]*1000:.0f} | {sp} | {r['acc']:.4f} | {r['acc_normal']:.4f} | "
            f"{r['acc_tb']:.4f} | {r['agreement']:.4f} | {r['max_logit_dev']:.2e} |")
    for r in results:
        if r.get("failed"):
            lines.append(f"| {r['label']} | did not run, see notes | | | | | | | | | |")
    table = "\n".join(lines)
    (ART / "results_table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
