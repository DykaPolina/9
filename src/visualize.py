from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_overlay(image: np.ndarray, mask: np.ndarray, pred: np.ndarray, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Image")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred, cmap="gray")
    axes[2].set_title("Prediction")
    axes[3].imshow(image, cmap="gray")
    axes[3].imshow(pred, alpha=0.5, cmap="autumn")
    axes[3].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
