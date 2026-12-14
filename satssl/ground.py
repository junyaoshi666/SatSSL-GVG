"""Convert user-supplied frozen visual tokens to one unit vector per area and day."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def image_features(tokens, num_prefix_tokens):
    """DINOv3 ViT-S/16 outputs, including the class token and all prefix tokens."""
    if tokens.ndim != 3 or tokens.size(-1) != 384 or not 1 <= num_prefix_tokens < tokens.size(1):
        raise ValueError("Expected [images, tokens, 384] and a valid prefix length.")
    return torch.cat([tokens[:, 0], tokens[:, num_prefix_tokens:].mean(1)], 1).float()


@torch.no_grad()
def fit_pca(features):
    """Fit centered, unwhitened PCA on unlabeled pretraining images only."""
    if features.ndim != 2 or features.shape[1] != 768 or len(features) < 257:
        raise ValueError("Need at least 257 images and 768 columns for centered 256-D PCA.")
    x = features.double()
    mean = x.mean(0)
    centered = x - mean
    _, vectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
    return mean, vectors[:, -256:].flip(1)


@torch.no_grad()
def aggregate(features, groups, pca):
    """groups[i] is the zero-based paired record receiving image i. No missing groups."""
    mean, components = pca
    projected = ((features.double() - mean) @ components).float()
    if not torch.isfinite(projected).all() or (projected.norm(dim=1) < 1e-12).any():
        raise ValueError("Invalid PCA projection.")
    groups = torch.as_tensor(groups, device=features.device)
    if groups.shape != (len(features),) or groups.is_floating_point() or not len(groups):
        raise ValueError("Supply one integer group index per image.")
    groups = groups.long()
    if groups.min() != 0 or groups.max() >= len(groups):
        raise ValueError("Use consecutive group indices starting at 0.")
    counts = groups.bincount()
    if not counts.all():
        raise ValueError("Every area–date record needs at least one image.")
    total = torch.zeros((len(counts), 256), device=features.device, dtype=torch.float64)
    total.index_add_(0, groups, F.normalize(projected, dim=1).double())
    average = total / counts[:, None]
    if (average.norm(dim=1) < 1e-12).any():
        raise ValueError("Degenerate area–date vector.")
    return F.normalize(average, dim=1).float()
