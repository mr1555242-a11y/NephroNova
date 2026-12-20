​NephroNova / AstroNephro-AD
​Repository Blueprint
​Unsupervised Kidney Biopsy AI Pipeline (Open KPMP Data)
​A modular Python repository and README.md for self-supervised anomaly discovery on open KPMP whole-slide images (including KPMP ID: 29-10007).
​1. Project Overview
​NephroNova (AstroNephro-AD) is an unsupervised computational pathology pipeline adapted from astronomical anomaly-detection principles—background subtraction, residual flux mapping, and latent-density outlier scoring—to high-resolution open KPMP kidney biopsy whole-slide images (WSIs), requiring zero manual pixel annotations.
​Data Compliance: Uses exclusively publicly available (open) KPMP data. No controlled-access data, DUAs, or external slide sources are used.
​Key Findings Supported:
​Finding F-01: Multiscale anomaly score heatmaps overlaid on kidney tissue (e.g., KPMP ID: 29-10007) localize glomerular boundary disruption via elevated reconstruction residual scores.
​Finding F-02: High-residual attention clusters isolate tubulointerstitial structural motifs strictly via unsupervised learning without manual annotation.
​2. Pipeline Architecture
​Open KPMP WSI (.svs /  .tiff / .png):
​[1] Preprocessing & Artifact Filtering (src/filter_artifacts.py):
​Tissue mask (HSV/Otsu) -> Blur/fold/pen rejection -> Patch grid (256x256 @ 20x).
​[2] Self-Supervised Embedding & Anomaly Score (src/extract_features.py):
​Frozen ViT/DINO-style embeddings (e.g., pretuned ViT/ResNet feature extractor in eval mode) with L2 normalization.
​Reconstruction Residual (r_i): Computed as mean squared error (MSE) between input patch x_i and its unsupervised autoencoder reconstruction x_hati: r_i = ||x_i - x_hati||^2.
​[3] Composite Anomaly Scoring (src/anomaly_scoring.py):
​kNN Density Score (d_kNN_i): Mean Euclidean distance from z_i to its k nearest neighbors in the reference embedding bank (larger = sparser/more anomalous region).
​Mahalanobis Density Score (d_M_i): Distance to the reference latent distribution using shrinkage-regularized covariance Sigma_lambda = Sigma + lambda*I: d_M_i = sqrt((z_i - mu)^top * Sigma_lambda^(-1) * (z_i - mu)).
​Composite Anomaly Score (A_i): Weighted sum of z-score normalized components: A_i = w_r*r_tilde_i + w_k*d_kNN_tilde_i + w_m*d_M_tilde_i.
​Default weights: w_r = 0.45, w_k = 0.30, w_m = 0.25.
​Severity Ranking & Metadata Linking
​Slid-level top-k aggregation, motif clustering, and KPMP clinical/molecular metadata linking via src/rank_severity.py and run_pipeline.py.
​Outputs:
​Patch CSVs, anomaly heatmaps, and ranked triage table (CSV/JSON).
​3. Setup & Usage
​Clone repo: git clone https://github.com/your-org/nephronova-astronephro-ad.git
cd nephronova-astronephro-ad
Environment:python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Run pipeline:  --input_dir ./data/kpmp_patches \
  --output_dir ./outputs
  
