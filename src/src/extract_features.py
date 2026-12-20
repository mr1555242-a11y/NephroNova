import torch
import numpy as np

def extract_patch_features(patch_torch, model):
    """Extracts L2 normalized embeddings from frozen backbone."""
    model.eval()
    with torch.no_grad():
        features = model(patch_torch.unsqueeze(0)).squeeze()
        features = features / torch.norm(features, p=2, dim=-1, keepdim=True)
    return features.cpu().numpy()

def compute_reconstruction_residual(patch_input, patch_reconstructed):
    """Mean Squared Error (MSE) reconstruction residual."""
    return np.mean((patch_input - patch_reconstructed) ** 2)
