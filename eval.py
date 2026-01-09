from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data import BONBIDHIESliceDataset, load_split
from src.metrics import dice_score, iou_score
from src.model import UNet2D
from src.visualize import save_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate U-Net on BONBID-HIE")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = Path(config.data["root"])
    test_ids = load_split("splits/test.json")

    dataset = BONBIDHIESliceDataset(
        root=data_root,
        images_dir=config.data["images_dir"],
        masks_dir=config.data["masks_dir"],
        image_ext=config.data["image_ext"],
        mask_ext=config.data["mask_ext"],
        patient_ids=test_ids,
        image_size=tuple(config.data["image_size"]),
        normalization=config.data["normalization"],
        min_lesion_pixels=config.data["min_lesion_pixels"],
        oversample_factor=1,
        training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.training["batch_size"],
        shuffle=False,
        num_workers=config.training["num_workers"],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(
        in_channels=config.model["in_channels"],
        out_channels=config.model["out_channels"],
        base_channels=config.model["base_channels"],
    ).to(device)
    checkpoint = torch.load(
        Path(config.outputs["artifacts_dir"]) / config.outputs["best_model_name"],
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    threshold = config.metrics["threshold"]
    dice_values = []
    iou_values = []

    overlays_dir = Path(config.outputs["overlays_dir"])
    overlays_dir.mkdir(parents=True, exist_ok=True)
    overlay_count = 0

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(loader, desc="Test")):
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)
            bin_preds = (preds > threshold).float()
            dice_values.append(dice_score(bin_preds, masks).item())
            iou_values.append(iou_score(bin_preds, masks).item())

            if overlay_count < 20:
                batch_images = images.cpu().numpy()
                batch_masks = masks.cpu().numpy()
                batch_preds = bin_preds.cpu().numpy()
                for item_idx in range(images.size(0)):
                    if overlay_count >= 20:
                        break
                    image = batch_images[item_idx, 0]
                    mask = batch_masks[item_idx, 0]
                    pred = batch_preds[item_idx, 0]
                    output_path = overlays_dir / f"overlay_{batch_idx}_{item_idx}.png"
                    save_overlay(image, mask, pred, output_path)
                    overlay_count += 1

    metrics = {
        "dice": float(np.mean(dice_values)) if dice_values else 0.0,
        "iou": float(np.mean(iou_values)) if iou_values else 0.0,
        "num_samples": len(dataset),
    }

    reports_dir = Path(config.outputs["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "metrics_test.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(f"Saved test metrics to {report_path}")
    print(metrics)


if __name__ == "__main__":
    main()
