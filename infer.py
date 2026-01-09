from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

from src.config import load_config
from src.data import normalize_intensity, resize_pair
from src.model import UNet2D
from src.visualize import save_overlay


def predict_volume(
    model: torch.nn.Module,
    volume: np.ndarray,
    image_size: tuple[int, int],
    normalization: str,
    device: torch.device,
    threshold: float,
) -> np.ndarray:
    preds = []
    model.eval()
    with torch.no_grad():
        for idx in range(volume.shape[-1]):
            slice_img = volume[..., idx]
            resized, _ = resize_pair(slice_img, slice_img, image_size)
            normalized = normalize_intensity(resized, normalization)
            tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
            output = model(tensor)
            bin_pred = (output > threshold).float().cpu().numpy()[0, 0]
            preds.append(bin_pred)
    return np.stack(preds, axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference for BONBID-HIE U-Net")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--input", required=True, help="Path to input NIfTI file or directory")
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    if input_path.is_dir():
        cases = sorted(input_path.glob(f"*{config.data['image_ext']}"))
    else:
        cases = [input_path]

    for case_path in tqdm(cases, desc="Infer"):
        image = nib.load(str(case_path))
        volume = image.get_fdata().astype(np.float32)
        pred_mask = predict_volume(
            model,
            volume,
            tuple(config.data["image_size"]),
            config.data["normalization"],
            device,
            config.metrics["threshold"],
        )

        mask_path = output_dir / f"{case_path.stem}_mask.nii.gz"
        nib.save(nib.Nifti1Image(pred_mask.astype(np.float32), image.affine), str(mask_path))

        mid_slice = pred_mask.shape[-1] // 2
        overlay_path = output_dir / f"{case_path.stem}_overlay.png"
        save_overlay(
            volume[..., mid_slice],
            np.zeros_like(pred_mask[..., mid_slice]),
            pred_mask[..., mid_slice],
            overlay_path,
        )
        print(f"Saved mask to {mask_path} and overlay to {overlay_path}")


if __name__ == "__main__":
    main()
