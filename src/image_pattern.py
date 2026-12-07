"""
Simple, clean Computer Vision helper module for ASTRA-PR Observatory:
  - SkyPatchCNN: lightweight 4-block PyTorch CNN (trained 100% from scratch)
  - extract_sky_patch_features: 16 handcrafted OpenCV visual descriptors
  - load_cnn_checkpoint & predict_cnn: instant inference in Streamlit without retraining
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

IMAGE_CLASSES = ["GALAXY", "QSO", "STAR"]
CNN_INPUT_SIZE = 64

IMAGE_FEATURE_NAMES = [
    "peak_intensity",
    "mean_intensity",
    "core_r4_flux_ratio",
    "halo_r16_flux_ratio",
    "concentration_index",
    "spatial_spread",
    "ellipticity",
    "asymmetry_index",
    "edge_density",
    "laplacian_sharpness",
    "hu_moment_1",
    "hu_moment_2",
    "blue_red_ratio",
    "green_red_ratio",
    "center_brightness_std",
    "color_saturation_mean",
]


class SkyPatchCNN(nn.Module):
    """Lightweight 4-block CNN trained from scratch on real telescope cutouts."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _SkyTensorDataset(Dataset):
    def __init__(self, images_chw, labels, mean, std, augment=False):
        self.images = images_chw.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.mean = mean.reshape(3, 1, 1).astype(np.float32)
        self.std = std.reshape(3, 1, 1).astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.augment:
            k = int(np.random.randint(0, 4))
            if k > 0:
                img = np.rot90(img, k, axes=(1, 2)).copy()
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=2).copy()
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()
        img = (img - self.mean) / (self.std + 1e-6)
        return torch.from_numpy(img), torch.tensor(self.labels[idx], dtype=torch.long)


def _pil_to_cnn_chw(pil_image: Image.Image) -> np.ndarray:
    arr = np.asarray(
        pil_image.convert("RGB").resize((CNN_INPUT_SIZE, CNN_INPUT_SIZE), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    return np.transpose(arr, (2, 0, 1))


def load_cnn_checkpoint(weights_path: Path) -> tuple[SkyPatchCNN, np.ndarray, np.ndarray]:
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = SkyPatchCNN(num_classes=len(IMAGE_CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, np.asarray(ckpt["mean"], dtype=np.float32), np.asarray(ckpt["std"], dtype=np.float32)


def predict_cnn(
    pil_image: Image.Image,
    model: SkyPatchCNN,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[str, np.ndarray]:
    chw = _pil_to_cnn_chw(pil_image)
    norm = (chw - mean.reshape(3, 1, 1)) / (std.reshape(3, 1, 1) + 1e-6)
    tensor = torch.from_numpy(norm).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1).numpy()[0]
    return IMAGE_CLASSES[int(np.argmax(probs))], probs


def extract_sky_patch_features(pil_image: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    """Extract 16 simple handcrafted OpenCV features from any RGB celestial image."""
    rgb_u8 = np.array(pil_image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
    rgb = rgb_u8.astype(np.float32)
    gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0

    bg = float(np.percentile(gray, 25))
    flux = np.clip(gray - bg, 0.0, 1.0)

    yy, xx = np.mgrid[0:96, 0:96]
    center_win = (np.abs(xx - 48) <= 22) & (np.abs(yy - 48) <= 22)
    win_flux = flux * center_win
    win_total = float(win_flux.sum()) + 1e-6
    cy = float((yy * win_flux).sum() / win_total)
    cx = float((xx * win_flux).sum() / win_total)
    r_dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    core_r4 = float(flux[r_dist <= 4.0].sum())
    core_r8 = float(flux[r_dist <= 8.0].sum())
    halo_r16 = float(flux[(r_dist > 8.0) & (r_dist <= 20.0)].sum())
    r24_total = float(flux[r_dist <= 24.0].sum()) + 1e-5

    core_r4_flux_ratio = float(np.clip(core_r4 / r24_total, 0.0, 1.0))
    halo_r16_flux_ratio = float(np.clip(halo_r16 / r24_total, 0.0, 1.0))
    concentration_index = float(np.clip(core_r8 / (halo_r16 + 1e-5), 0.0, 20.0))

    mu20 = float((((xx - cx) ** 2) * win_flux).sum() / win_total)
    mu02 = float((((yy - cy) ** 2) * win_flux).sum() / win_total)
    mu11 = float((((xx - cx) * (yy - cy)) * win_flux).sum() / win_total)
    spatial_spread = float(np.sqrt(max(0.0, mu20 + mu02)))

    num = np.sqrt((mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2))
    ellipticity = float(np.clip(num / ((mu20 + mu02) + 1e-6), 0.0, 1.0))

    crop = flux[24:72, 24:72]
    asymmetry_index = float(np.abs(crop - np.rot90(crop, 2)).sum() / (crop.sum() + 1e-5))

    edges = cv2.Canny(gray_u8[16:80, 16:80], 35, 110)
    edge_density = float((edges > 0).mean())
    lap_var = float(cv2.Laplacian(gray_u8[24:72, 24:72], cv2.CV_64F).var()) / 1000.0

    hu = cv2.HuMoments(cv2.moments(gray_u8[16:80, 16:80])).flatten()
    hu1 = float(-np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12))
    hu2 = float(-np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12))

    bright_mask = (flux > (0.15 * float(win_flux.max()) + 1e-4)) & center_win
    if bright_mask.sum() < 8:
        bright_mask = r_dist <= 10.0
    r_mean = float(rgb[:, :, 0][bright_mask].mean()) + 1.0
    g_mean = float(rgb[:, :, 1][bright_mask].mean()) + 1.0
    b_mean = float(rgb[:, :, 2][bright_mask].mean()) + 1.0

    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    color_sat = float(hsv[:, :, 1][bright_mask].mean()) / 255.0
    center_std = float(gray[24:72, 24:72].std())

    feats = {
        "peak_intensity": round(float(gray[24:72, 24:72].max()), 4),
        "mean_intensity": round(float(gray.mean()), 4),
        "core_r4_flux_ratio": round(core_r4_flux_ratio, 4),
        "halo_r16_flux_ratio": round(halo_r16_flux_ratio, 4),
        "concentration_index": round(concentration_index, 4),
        "spatial_spread": round(spatial_spread, 4),
        "ellipticity": round(ellipticity, 4),
        "asymmetry_index": round(asymmetry_index, 4),
        "edge_density": round(edge_density, 4),
        "laplacian_sharpness": round(lap_var, 4),
        "hu_moment_1": round(hu1, 4),
        "hu_moment_2": round(hu2, 4),
        "blue_red_ratio": round(b_mean / r_mean, 4),
        "green_red_ratio": round(g_mean / r_mean, 4),
        "center_brightness_std": round(center_std, 4),
        "color_saturation_mean": round(color_sat, 4),
    }
    vec = np.array([feats[k] for k in IMAGE_FEATURE_NAMES], dtype=np.float32).reshape(1, -1)
    return vec, feats


def train_image_pattern_models(
    real_images_dir: Path,
    samples_dir: Path,
    cnn_weights_path: Path,
    epochs: int = 32,
) -> dict[str, Any]:
    """Train Custom Scratch PyTorch CNN + Classic OpenCV SVM, KNN & K-Means on real DESI DR10 cutouts."""
    meta = pd.read_csv(real_images_dir / "metadata.csv")
    meta = meta[meta["class"].isin(IMAGE_CLASSES)].reset_index(drop=True)
    cls_to_id = {c: i for i, c in enumerate(IMAGE_CLASSES)}

    X_feats_list, X_imgs_list, y_list, valid_rows = [], [], [], []
    for _, row in meta.iterrows():
        img_path = real_images_dir / row["file"]
        if not img_path.exists():
            continue
        pil_img = Image.open(img_path).convert("RGB")
        vec, _ = extract_sky_patch_features(pil_img)
        X_feats_list.append(vec[0])
        X_imgs_list.append(_pil_to_cnn_chw(pil_img))
        y_list.append(cls_to_id[row["class"]])
        valid_rows.append(row.to_dict())

    X_feat = np.asarray(X_feats_list, dtype=np.float32)
    X_img = np.asarray(X_imgs_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)

    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.20, random_state=42, stratify=y)

    samples_dir.mkdir(parents=True, exist_ok=True)
    for old in list(samples_dir.glob("*.png")) + list(samples_dir.glob("*.jpg")):
        old.unlink()
    gallery = []
    per_cls = {c: 0 for c in IMAGE_CLASSES}
    for i in idx_te:
        row = valid_rows[i]
        c = row["class"]
        if per_cls[c] < 3:
            per_cls[c] += 1
            dst = f"real_{c.lower()}_{per_cls[c]}.jpg"
            shutil.copy2(real_images_dir / row["file"], samples_dir / dst)
            gallery.append(
                {
                    "file": dst,
                    "true_label": c,
                    "alpha": row.get("alpha"),
                    "delta": row.get("delta"),
                    "redshift": row.get("redshift"),
                }
            )

    X_tr_f, X_te_f = X_feat[idx_tr], X_feat[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    svm_img = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=5.0, probability=True, random_state=42))])
    knn_img = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan"))])
    km_img = Pipeline([("scaler", StandardScaler()), ("kmeans", KMeans(n_clusters=3, n_init=25, random_state=42))])

    svm_img.fit(X_tr_f, y_tr)
    knn_img.fit(X_tr_f, y_tr)
    km_img.fit(X_tr_f)

    svm_pred = svm_img.predict(X_te_f)
    knn_pred = knn_img.predict(X_te_f)
    km_labels_tr = km_img.predict(X_tr_f)
    km_sil = float(silhouette_score(km_img.named_steps["scaler"].transform(X_tr_f), km_labels_tr))

    cluster_names = {
        c: f"Visual Cluster {c} ({IMAGE_CLASSES[int(pd.Series(y_tr[km_labels_tr == c]).mode().iloc[0])]}-Dominant Morphology)"
        for c in range(3)
    }

    torch.manual_seed(42)
    np.random.seed(42)
    sub_tr, sub_val = train_test_split(np.arange(len(idx_tr)), test_size=0.15, random_state=42, stratify=y_tr)
    img_tr_sub, y_tr_sub = X_img[idx_tr[sub_tr]], y_tr[sub_tr]
    img_val_sub, y_val_sub = X_img[idx_tr[sub_val]], y_tr[sub_val]
    img_te = X_img[idx_te]

    ch_mean = img_tr_sub.mean(axis=(0, 2, 3))
    ch_std = img_tr_sub.std(axis=(0, 2, 3)) + 1e-6

    dl_tr = DataLoader(_SkyTensorDataset(img_tr_sub, y_tr_sub, ch_mean, ch_std, augment=True), batch_size=32, shuffle=True)
    dl_val = DataLoader(_SkyTensorDataset(img_val_sub, y_val_sub, ch_mean, ch_std, augment=False), batch_size=64, shuffle=False)
    dl_te = DataLoader(_SkyTensorDataset(img_te, y_te, ch_mean, ch_std, augment=False), batch_size=64, shuffle=False)

    model = SkyPatchCNN(num_classes=len(IMAGE_CLASSES))
    n_params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_state = -1.0, None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for bx, by in dl_tr:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_n += len(by)
        scheduler.step()

        model.eval()
        val_loss_sum, val_correct, val_n = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in dl_val:
                out = model(bx)
                val_loss_sum += float(criterion(out, by).item()) * len(by)
                val_correct += int((out.argmax(dim=1) == by).sum().item())
                val_n += len(by)

        val_acc = val_correct / max(1, val_n)
        history["epoch"].append(ep)
        history["train_loss"].append(round(tr_loss_sum / max(1, tr_n), 4))
        history["val_loss"].append(round(val_loss_sum / max(1, val_n), 4))
        history["val_acc"].append(round(val_acc, 4))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    cnn_train_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    cnn_preds = []
    with torch.no_grad():
        for bx, _ in dl_te:
            cnn_preds.extend(model(bx).argmax(dim=1).numpy().tolist())
    cnn_pred = np.asarray(cnn_preds, dtype=np.int64)

    cnn_weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": ch_mean.tolist(),
            "std": ch_std.tolist(),
            "classes": IMAGE_CLASSES,
            "input_size": CNN_INPUT_SIZE,
        },
        cnn_weights_path,
    )

    return {
        "image_source": "DESI Legacy Imaging Surveys DR10 (Real Telescope Cutouts matched to SDSS DR17 RA/DEC)",
        "cnn_weights_file": cnn_weights_path.name,
        "cnn_params": n_params,
        "cnn_history": history,
        "svm_model": svm_img,
        "knn_model": knn_img,
        "kmeans_model": km_img,
        "cluster_names": cluster_names,
        "classes": IMAGE_CLASSES,
        "feature_names": IMAGE_FEATURE_NAMES,
        "gallery": gallery,
        "metrics": {
            "n_samples": int(len(y)),
            "n_train": int(len(idx_tr)),
            "n_test": int(len(idx_te)),
            "cnn_accuracy": float(accuracy_score(y_te, cnn_pred)),
            "cnn_f1": float(f1_score(y_te, cnn_pred, average="macro")),
            "cnn_cm": confusion_matrix(y_te, cnn_pred).tolist(),
            "cnn_train_sec": cnn_train_sec,
            "cnn_params": n_params,
            "svm_accuracy": float(accuracy_score(y_te, svm_pred)),
            "svm_f1": float(f1_score(y_te, svm_pred, average="macro")),
            "svm_cm": confusion_matrix(y_te, svm_pred).tolist(),
            "knn_accuracy": float(accuracy_score(y_te, knn_pred)),
            "knn_f1": float(f1_score(y_te, knn_pred, average="macro")),
            "knn_cm": confusion_matrix(y_te, knn_pred).tolist(),
            "kmeans_silhouette": km_sil,
        },
    }
