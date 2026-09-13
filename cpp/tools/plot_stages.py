"""Per image latency by stage, from the JSON files trt_pipeline run --json writes.

    python cpp/tools/plot_stages.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
STAGES = [("upload", "#2a78d6"), ("preprocess", "#eb6834"), ("infer", "#1baf7a"), ("download", "#eda100")]
ROWS = [
    ("CUDA kernels", "run_fp16_gpu_b32.json"),
    ("CPU, 8 threads", "run_fp16_cpu_t8_b32.json"),
    ("CPU, 1 thread", "run_fp16_cpu_t1_b32.json"),
]


def main():
    fig, ax = plt.subplots(figsize=(8.5, 3.0), dpi=160)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for y, (label, fname) in enumerate(ROWS):
        r = json.loads((RES / fname).read_text())
        left = 0.0
        for stage, color in STAGES:
            w = r["stages_ms"][stage]["p50_ms"] / r["batch"]
            ax.barh(y, w, left=left, height=0.55, color=color, edgecolor="#fcfcfb", linewidth=2,
                    label=stage if y == 0 else None)
            left += w
        ax.text(left + 0.08, y, f"{left:.2f} ms", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS], fontsize=9, color="#0b0b0b")
    ax.invert_yaxis()
    ax.set_xlabel("milliseconds per image, TensorRT FP16, batch 32 (p50 of each stage)", fontsize=9, color="#52514e")
    ax.tick_params(axis="x", labelsize=8, colors="#52514e")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Where the time goes per radiograph", loc="left", fontsize=11, color="#0b0b0b")
    fig.tight_layout()
    out = RES / "stage_breakdown.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
