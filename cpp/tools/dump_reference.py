"""Write the reference the C++ pipeline is checked against.

For every test image in bench/artifacts/split.json this records exactly what the Python
training and evaluation code fed the model:

  reference/resized_u8.bin    N x 224 x 224 uint8, Pillow bilinear resize of the grayscale image
  reference/inputs_f32.bin    N x 3 x 224 x 224 float32, the full torchvision eval transform
  reference/reference.json    file names, labels, image sizes, and CPU FP32 PyTorch logits

Logits come from the CPU on purpose. On the GPU, TF32 changes convolution results enough to
flip a prediction (see bench/README.md), so a GPU reference would not be a reference.

    python cpp/tools/dump_reference.py --data <MontgomerySet/CXR_png>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "bench" / "artifacts"
SIZE = 224


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory holding the Montgomery CXR_png files")
    ap.add_argument("--out", default=str(ROOT / "cpp" / "reference"))
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((ART / "split.json").read_text())
    names = split["test_files"]

    # identical to the eval transform in bench/train_export.py
    tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    model = resnet50()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(ART / "resnet50_montgomery.pt", map_location="cpu"))
    model.eval()

    resized, inputs, sizes = [], [], []
    for n in names:
        img = Image.open(data / n)
        assert img.mode == "L", f"{n} is {img.mode}, expected 8 bit grayscale"
        sizes.append(list(img.size))
        resized.append(np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8))
        inputs.append(tf(img.convert("RGB")).numpy())

    x = np.stack(inputs).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(x)).numpy()

    np.stack(resized).tofile(out / "resized_u8.bin")
    x.tofile(out / "inputs_f32.bin")
    ref = {
        "size": SIZE,
        "files": names,
        "labels": [int(Path(n).stem[-1]) for n in names],
        "image_sizes_wh": sizes,
        "logits_cpu_fp32": logits.tolist(),
    }
    (out / "reference.json").write_text(json.dumps(ref, indent=1))
    acc = float((logits.argmax(1) == np.array(ref["labels"])).mean())
    print(f"{len(names)} images, CPU FP32 accuracy {acc:.4f}, wrote {out}")


if __name__ == "__main__":
    main()
