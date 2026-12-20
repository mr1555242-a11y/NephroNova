import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from torchvision import models, transforms


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# 1. Preprocessing & Artifact Filtering
def create_tissue_mask(image_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    blurred = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary > 0


def has_blur_or_pen(patch_rgb: np.ndarray, blur_var_thresh: float = 50.0) -> tuple[bool, str]:
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < blur_var_thresh:
        return True, "blur"

    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
    pen_mask = (hsv[:, :, 1] > 150) & ((hsv[:, :, 0] < 20) | (hsv[:, :, 0] > 130))
    if float(np.mean(pen_mask)) > 0.05:
        return True, "pen_artifact"

    return False, "clean"


# 2. Feature Extraction & Simple Autoencoder Residual
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def load_backbone(device: torch.device) -> nn.Module:
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(weights=None)
    model.fc = nn.Identity()
    model.to(device)
    model.eval()
    return model


def extract_embedding_and_residual(
    patch_rgb: np.ndarray,
    backbone: nn.Module,
    autoencoder: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    tensor = transform(patch_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = backbone(tensor).squeeze(0)
        emb = emb / (torch.norm(emb, p=2) + 1e-8)

        recon = autoencoder(tensor)
        residual = float(torch.mean((tensor - recon) ** 2).item())

    return emb.cpu().numpy(), residual


# 3. Unsupervised Anomaly Scoring
class AnomalyScorer:
    def __init__(self, embeddings: np.ndarray, k: int = 15):
        n_samples = embeddings.shape[0]
        effective_k = max(1, min(k, n_samples - 1))
        self.use_knn = n_samples > 1
        if self.use_knn:
            self.nn = NearestNeighbors(n_neighbors=effective_k + 1, metric="cosine")
            self.nn.fit(embeddings)

        self.mean = np.mean(embeddings, axis=0)
        if n_samples > 1:
            cov = np.cov(embeddings, rowvar=False)
            reg = 1e-3 * np.eye(cov.shape[0])
            self.inv_cov = np.linalg.pinv(cov + reg)
        else:
            self.inv_cov = np.eye(embeddings.shape[1])

    def score(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        knn_scores = []
        mahal_scores = []
        for emb in embeddings:
            if self.use_knn:
                dists, _ = self.nn.kneighbors(emb.reshape(1, -1))
                knn_val = float(np.mean(dists[0][1:])) if dists.shape[1] > 1 else float(dists[0][0])
            else:
                knn_val = 0.0

            diff = emb - self.mean
            mahal_val = float(np.sqrt(max(0.0, diff.T @ self.inv_cov @ diff)))

            knn_scores.append(knn_val)
            mahal_scores.append(mahal_val)

        return np.array(knn_scores), np.array(mahal_scores)


def z_normalize(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def save_heatmap(patch_ids: list[str], scores: np.ndarray, out_path: Path) -> None:
    n = len(scores)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    grid = np.zeros((rows, cols), dtype=np.float32)
    for idx, val in enumerate(norm):
        r, c = divmod(idx, cols)
        grid[r, c] = val

    canvas = cv2.resize((grid * 255).astype(np.uint8), (cols * 64, rows * 64), interpolation=cv2.INTER_NEAREST)
    heatmap = cv2.applyColorMap(canvas, cv2.COLORMAP_JET)
    cv2.imwrite(str(out_path), heatmap)


def main() -> None:
    parser = argparse.ArgumentParser(description="NephroNova unsupervised patch anomaly pipeline")
    parser.add_argument("--input_dir", required=True, help="Directory containing biopsy patch images")
    parser.add_argument("--output_dir", required=True, help="Directory for CSV, JSON, and heatmap outputs")
    parser.add_argument("--top_k", type=int, default=50, help="Number of top anomalous patches in summary")
    parser.add_argument("--k_neighbors", type=int, default=15, help="k for kNN density scoring")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    if not image_paths:
        raise FileNotFoundError(f"No patch images found in {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(device)
    autoencoder = ConvAutoencoder().to(device)
    autoencoder.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    records = []
    embeddings = []

    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tissue_mask = create_tissue_mask(rgb)
        tissue_ratio = float(np.mean(tissue_mask))

        is_artifact, status = has_blur_or_pen(rgb)
        if is_artifact or tissue_ratio < 0.05:
            records.append({
                "patch_id": img_path.name,
                "status": status if is_artifact else "low_tissue",
                "tissue_ratio": tissue_ratio,
                "residual": np.nan,
                "knn_score": np.nan,
                "mahalanobis_score": np.nan,
                "composite_anomaly_score": np.nan,
            })
            continue

        emb, residual = extract_embedding_and_residual(rgb, backbone, autoencoder, transform, device)
        embeddings.append(emb)
        records.append({
            "patch_id": img_path.name,
            "status": "clean",
            "tissue_ratio": tissue_ratio,
            "residual": residual,
            "knn_score": 0.0,
            "mahalanobis_score": 0.0,
            "composite_anomaly_score": 0.0,
        })

    clean_indices = [i for i, r in enumerate(records) if r["status"] == "clean"]
    if not clean_indices:
        raise RuntimeError("All patches were filtered out as artifacts or empty background.")

    emb_matrix = np.vstack(embeddings)
    residuals = np.array([records[i]["residual"] for i in clean_indices], dtype=np.float64)

    scorer = AnomalyScorer(emb_matrix, k=args.k_neighbors)
    knn_scores, mahal_scores = scorer.score(emb_matrix)

    composite = (
        0.45 * z_normalize(residuals)
        + 0.30 * z_normalize(knn_scores)
        + 0.25 * z_normalize(mahal_scores)
    )

    for idx_pos, rec_idx in enumerate(clean_indices):
        records[rec_idx]["knn_score"] = float(knn_scores[idx_pos])
        records[rec_idx]["mahalanobis_score"] = float(mahal_scores[idx_pos])
        records[rec_idx]["composite_anomaly_score"] = float(composite[idx_pos])

    df = pd.DataFrame(records)
    ranked_df = df.sort_values(by="composite_anomaly_score", ascending=False, na_position="last").reset_index(drop=True)

    csv_path = output_dir / "ranked_anomalies.csv"
    ranked_df.to_csv(csv_path, index=False)

    top_df = ranked_df.dropna(subset=["composite_anomaly_score"]).head(args.top_k)
    json_path = output_dir / "top_triage.json"
    json_path.write_text(top_df.to_json(orient="records", indent=2), encoding="utf-8")

    heatmap_path = output_dir / "anomaly_heatmap.png"
    save_heatmap(top_df["patch_id"].tolist(), top_df["composite_anomaly_score"].to_numpy(), heatmap_path)

    print(f"Processed {len(df)} patches ({len(clean_indices)} clean).")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Heatmap: {heatmap_path}")


if __name__ == "__main__":
    main()
