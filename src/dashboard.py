# src/dashboard.py
# Module 5: Builds the 3-panel summary dashboard directly from saved Module 1-4 artifacts
# and saves outputs/figures/dashboard.png at 150 DPI (FR-5.1, FR-5.2, FR-5.3).

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_dashboard(
    y_test,
    y_scores,
    attention_weights,
    sequence: str,
    latencies: dict,
    save_path=None,
    model_name: str = "Risk Classifier",
):
    out_path = Path(save_path) if save_path is not None else ROOT_DIR / "outputs" / "figures" / "dashboard.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: ROC curve from Module 1
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2, label=f"{model_name} (AUC = {roc_auc:.2f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    axes[0].set_title("Panel A: Risk Classifier ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Panel B: Self-Attention Heatmap from Module 2
    im = axes[1].imshow(attention_weights, cmap="viridis")
    axes[1].set_xticks(range(len(sequence)))
    axes[1].set_yticks(range(len(sequence)))
    axes[1].set_xticklabels(list(sequence), fontsize=8)
    axes[1].set_yticklabels(list(sequence), fontsize=8)
    axes[1].set_xlabel("Key Position")
    axes[1].set_ylabel("Query Position")
    axes[1].set_title("Panel B: mRNA Self-Attention Weights")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel C: RAG vs LLM Latency Comparison Bar Chart from Modules 3 & 4
    stages = list(latencies.keys())
    times = list(latencies.values())
    bars = axes[2].bar(stages, times, color=["#0F6E6E", "#1F3A5F"], width=0.5)
    axes[2].set_title("Panel C: RAG vs. LLM Latency (seconds)")
    axes[2].set_ylabel("Latency (seconds)")
    max_t = max(times) if times else 1.0
    axes[2].set_ylim(0, max_t * 1.25)
    for bar, val in zip(bars, times):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            val + (max_t * 0.03),
            f"{val:.3f}s",
            ha="center",
            fontweight="bold",
        )
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved 3-panel dashboard to {out_path} (150 DPI)")


def run_module_5(out_dir=None):
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"

    with open(output_root / "roc_data.json", "r", encoding="utf-8") as f:
        roc_data = json.load(f)

    attn_npz = np.load(output_root / "attention_data.npz")
    weights = attn_npz["weights"]
    sequence = str(attn_npz["sequence"])

    with open(output_root / "pipeline_latencies.json", "r", encoding="utf-8") as f:
        latencies = json.load(f)

    build_dashboard(
        y_test=roc_data["y_test"],
        y_scores=roc_data["y_scores"],
        attention_weights=weights,
        sequence=sequence,
        latencies=latencies,
        save_path=output_root / "figures" / "dashboard.png",
        model_name=roc_data.get("best_model", "Best Model").replace("_", " ").title(),
    )


if __name__ == "__main__":
    run_module_5()
