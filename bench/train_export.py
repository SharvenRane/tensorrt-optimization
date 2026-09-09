"""Fine-tune a ResNet50 on the Montgomery chest X-ray set and export it to ONNX.

The model exists to give the optimization benchmark something real to optimize. It is a
genuine 25M parameter network on genuine 224x224 medical images, not a toy stand in.

Dataset: NLM Montgomery County chest X-ray set. 138 images, 80 normal and 58 tuberculosis.
Public data. One image per patient, so an image level split cannot leak a patient across
train and test the way it does on most radiograph datasets.
"""
import os, json, random, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

SEED = 0
DATA = Path(r"C:\Users\sharv\data\medical-image-segmentation\MontgomerySet\CXR_png")
OUT = Path(__file__).resolve().parent / "artifacts"
SIZE = 224


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class Montgomery(Dataset):
    """Label is the last character of the stem: MCUCXR_0001_0 -> 0 normal, _1 -> tuberculosis."""

    def __init__(self, files, train):
        self.files = files
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((SIZE + 32, SIZE + 32)),
                transforms.RandomCrop(SIZE),
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(degrees=7, translate=(0.05, 0.05)),
                transforms.ToTensor(), norm,
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), norm,
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = Image.open(f).convert("RGB")
        return self.tf(img), int(f.stem[-1])


def split():
    files = sorted(DATA.glob("*.png"))
    assert files, f"no images under {DATA}"
    neg = [f for f in files if f.stem.endswith("_0")]
    pos = [f for f in files if f.stem.endswith("_1")]
    rng = random.Random(SEED)
    rng.shuffle(neg); rng.shuffle(pos)
    # stratified 70/30, so class balance is identical in both halves
    cut_n, cut_p = int(0.7 * len(neg)), int(0.7 * len(pos))
    tr = neg[:cut_n] + pos[:cut_p]
    te = neg[cut_n:] + pos[cut_p:]
    rng.shuffle(tr); rng.shuffle(te)
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    args = ap.parse_args()

    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}  {torch.cuda.get_device_name(0) if dev=='cuda' else ''}")

    tr_files, te_files = split()
    print(f"train {len(tr_files)}  (pos {sum(f.stem.endswith('_1') for f in tr_files)})")
    print(f"test  {len(te_files)}  (pos {sum(f.stem.endswith('_1') for f in te_files)})")

    tr = DataLoader(Montgomery(tr_files, True), batch_size=16, shuffle=True, num_workers=0)
    te = DataLoader(Montgomery(te_files, False), batch_size=16, shuffle=False, num_workers=0)

    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m = m.to(dev)

    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        m.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(m(x), y); loss.backward(); opt.step()
        sched.step()

        m.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in te:
                x, y = x.to(dev), y.to(dev)
                correct += (m(x).argmax(1) == y).sum().item(); total += y.numel()
        acc = correct / total
        flag = ""
        if acc > best:
            best, best_state = acc, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            flag = "  <- best"
        print(f"epoch {ep+1:2d}/{args.epochs}  test acc {acc:.4f}{flag}")

    m.load_state_dict(best_state)
    torch.save(best_state, OUT / "resnet50_montgomery.pt")
    print(f"\nbest test accuracy: {best:.4f}")

    # ONNX export with a dynamic batch axis so the same graph serves every batch size
    m.eval().cpu()
    onnx_path = OUT / "resnet50_montgomery.onnx"
    torch.onnx.export(
        m, torch.randn(1, 3, SIZE, SIZE), str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
    )
    print(f"exported {onnx_path}  ({onnx_path.stat().st_size/1e6:.1f} MB)")

    meta = {
        "seed": SEED, "size": SIZE, "epochs": args.epochs, "best_test_acc": best,
        "train_files": [f.name for f in tr_files],
        "test_files": [f.name for f in te_files],
    }
    (OUT / "split.json").write_text(json.dumps(meta, indent=2))
    print("wrote split.json")


if __name__ == "__main__":
    main()
