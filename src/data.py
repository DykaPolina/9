from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset


@dataclass
class SliceItem:
    patient_id: str
    slice_index: int
    has_lesion: bool


def load_split(path: str | Path) -> List[str]:
    split_path = Path(path)
    with split_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data.get("patients", [])


def load_nifti(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    image = nib.load(str(path))
    return image.get_fdata().astype(np.float32), image.affine


def normalize_intensity(image: np.ndarray, method: str) -> np.ndarray:
    if method == "zscore":
        mean = image.mean()
        std = image.std()
        if std < 1e-6:
            return image - mean
        return (image - mean) / std
    if method == "minmax":
        min_val = image.min()
        max_val = image.max()
        if max_val - min_val < 1e-6:
            return image - min_val
        return (image - min_val) / (max_val - min_val)
    raise ValueError(f"Unsupported normalization method: {method}")


def resize_pair(
    image: np.ndarray, mask: np.ndarray, size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    image_resized = resize(
        image,
        size,
        order=1,
        mode="reflect",
        preserve_range=True,
        anti_aliasing=True,
    ).astype(np.float32)
    mask_resized = resize(
        mask,
        size,
        order=0,
        mode="edge",
        preserve_range=True,
        anti_aliasing=False,
    ).astype(np.float32)
    return image_resized, mask_resized


class BONBIDHIESliceDataset(Dataset):
    def __init__(
        self,
        root: Path,
        images_dir: str,
        masks_dir: str,
        image_ext: str,
        mask_ext: str,
        patient_ids: List[str],
        image_size: Tuple[int, int],
        normalization: str,
        min_lesion_pixels: int,
        oversample_factor: int,
        training: bool,
    ) -> None:
        self.root = root
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_ext = image_ext
        self.mask_ext = mask_ext
        self.image_size = image_size
        self.normalization = normalization
        self.min_lesion_pixels = min_lesion_pixels
        self.oversample_factor = oversample_factor
        self.training = training
        self.items: List[SliceItem] = []
        self._build_index(patient_ids)

    def _build_index(self, patient_ids: List[str]) -> None:
        for patient_id in patient_ids:
            image_path = self.root / self.images_dir / f"{patient_id}{self.image_ext}"
            mask_path = self.root / self.masks_dir / f"{patient_id}{self.mask_ext}"
            if not image_path.exists() or not mask_path.exists():
                continue
            volume, _ = load_nifti(image_path)
            mask, _ = load_nifti(mask_path)
            for idx in range(volume.shape[-1]):
                mask_slice = mask[..., idx]
                has_lesion = int((mask_slice > 0).sum()) >= self.min_lesion_pixels
                self.items.append(SliceItem(patient_id, idx, has_lesion))
                if self.training and has_lesion:
                    for _ in range(self.oversample_factor - 1):
                        self.items.append(SliceItem(patient_id, idx, has_lesion))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.items[index]
        image_path = self.root / self.images_dir / f"{item.patient_id}{self.image_ext}"
        mask_path = self.root / self.masks_dir / f"{item.patient_id}{self.mask_ext}"
        volume, _ = load_nifti(image_path)
        mask, _ = load_nifti(mask_path)
        image_slice = volume[..., item.slice_index]
        mask_slice = mask[..., item.slice_index]
        image_slice, mask_slice = resize_pair(image_slice, mask_slice, self.image_size)
        image_slice = normalize_intensity(image_slice, self.normalization)
        mask_slice = (mask_slice > 0).astype(np.float32)
        image_tensor = torch.from_numpy(image_slice).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_slice).unsqueeze(0)
        return image_tensor, mask_tensor
