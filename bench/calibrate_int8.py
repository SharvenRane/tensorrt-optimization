"""Write a TensorRT INT8 calibration table from the training split.

ONNX Runtime's TensorRT provider will not calibrate for you. It reads a table that must
already exist, which is why enabling trt_int8_enable without one fails outright rather than
quietly giving you an uncalibrated engine. That failure is the good kind.

Calibration data is the 96 training images. The 42 test images are never touched here.
Choosing calibration data is the part of INT8 that actually decides your accuracy: the
ranges it observes become the quantization scales for every future input.
"""
import os, site, shutil, json
from pathlib import Path

for sp in site.getsitepackages():
    d = os.path.join(sp, "tensorrt_libs")
    if os.path.isdir(d):
        os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        break

import numpy as np
from PIL import Image
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      create_calibrator, write_calibration_table)

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ONNX = ART / "resnet50_montgomery.onnx"
CACHE = ART / "trt_cache"; CACHE.mkdir(parents=True, exist_ok=True)
DATA = Path(r"C:\Users\sharv\data\medical-image-segmentation\MontgomerySet\CXR_png")
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


class Reader(CalibrationDataReader):
    """Feeds calibration images one at a time. TensorRT records activation ranges from these."""

    def __init__(self, names):
        self.names = list(names)
        self.i = 0

    def get_next(self):
        if self.i >= len(self.names):
            return None
        img = Image.open(DATA / self.names[self.i]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
        a = ((a - MEAN) / STD)[None]
        self.i += 1
        return {"input": a}

    def rewind(self):
        self.i = 0


def main():
    train_files = json.loads((ART / "split.json").read_text())["train_files"]
    print(f"calibrating on {len(train_files)} training images (test split untouched)")

    calibrator = create_calibrator(
        ONNX,
        op_types_to_calibrate=None,
        augmented_model_path=str(ART / "augmented.onnx"),
        calibrate_method=CalibrationMethod.MinMax,
        use_external_data_format=True,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    calibrator.collect_data(Reader(train_files))
    ranges = calibrator.compute_data()
    print(f"collected ranges for {len(ranges.data)} tensors")

    cwd = os.getcwd()
    os.chdir(CACHE)
    try:
        write_calibration_table(ranges)
    finally:
        os.chdir(cwd)

    produced = list(CACHE.glob("calibration.*"))
    print("written:", [p.name for p in produced])
    src = CACHE / "calibration.flatbuffers"
    if src.exists():
        shutil.copy(src, CACHE / "calib.flatbuffers")
        print(f"table ready: {(CACHE/'calib.flatbuffers')} "
              f"({(CACHE/'calib.flatbuffers').stat().st_size} bytes)")
    else:
        raise SystemExit("no flatbuffers table produced")


if __name__ == "__main__":
    main()
