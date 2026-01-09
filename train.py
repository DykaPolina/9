from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data import BONBIDHIESliceDataset, load_split
from src.metrics import dice_loss, dice_score, iou_score
from src.model import UNet2D
from src.seed import set_seed


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    smooth: float,
) -> float:
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        preds = model(images)
        loss = dice_loss(preds, masks, smooth)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    smooth: float,
    threshold: float,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)
            loss = dice_loss(preds, masks, smooth)
            running_loss += loss.item() * images.size(0)
            bin_preds = (preds > threshold).float()
            running_dice += dice_score(bin_preds, masks, smooth).item() * images.size(0)
            running_iou += iou_score(bin_preds, masks, smooth).item() * images.size(0)
    dataset_size = len(loader.dataset)
    return (
        running_loss / dataset_size,
        running_dice / dataset_size,
        running_iou / dataset_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net on BONBID-HIE")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.project["seed"])

    data_root = Path(config.data["root"])
    train_ids = load_split("splits/train.json")
    val_ids = load_split("splits/val.json")

    train_dataset = BONBIDHIESliceDataset(
        root=data_root,
        images_dir=config.data["images_dir"],
        masks_dir=config.data["masks_dir"],
        image_ext=config.data["image_ext"],
        mask_ext=config.data["mask_ext"],
        patient_ids=train_ids,
        image_size=tuple(config.data["image_size"]),
        normalization=config.data["normalization"],
        min_lesion_pixels=config.data["min_lesion_pixels"],
        oversample_factor=config.data["oversample_factor"],
        training=True,
    )
    val_dataset = BONBIDHIESliceDataset(
        root=data_root,
        images_dir=config.data["images_dir"],
        masks_dir=config.data["masks_dir"],
        image_ext=config.data["image_ext"],
        mask_ext=config.data["mask_ext"],
        patient_ids=val_ids,
        image_size=tuple(config.data["image_size"]),
        normalization=config.data["normalization"],
        min_lesion_pixels=config.data["min_lesion_pixels"],
        oversample_factor=1,
        training=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training["batch_size"],
        shuffle=True,
        num_workers=config.training["num_workers"],
    )
    val_loader = DataLoader(
        val_dataset,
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
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training["learning_rate"])

    best_dice = -1.0
    artifacts_dir = Path(config.outputs["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = artifacts_dir / config.outputs["best_model_name"]

    for epoch in range(1, config.training["num_epochs"] + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config.loss["smooth"],
        )
        val_loss, val_dice, val_iou = evaluate(
            model,
            val_loader,
            device,
            config.loss["smooth"],
            config.metrics["threshold"],
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}"
        )
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.model,
                    "val_dice": best_dice,
                },
                best_model_path,
            )
            print(f"Saved new best model to {best_model_path}")


if __name__ == "__main__":
    main()
