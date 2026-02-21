"""
loss.py -- Loss functions for normal direction classification.

All losses use ignore_index=-1 to exclude transparent pixels.
No separate alpha mask argument is needed.

Available losses:
    masked    -- Standard cross-entropy, ignoring transparent pixels
    balanced  -- Inverse-frequency weighted cross-entropy per batch
    direction -- Cross-entropy + angular penalty between normal directions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -1
NUM_CLASSES = 9

# 3D unit normal vectors for each of the 9 directions (unnormalized)
_RAW_VECTORS = torch.tensor([
    [ 0,  0,  1],   # 0: Forward
    [ 0,  1,  1],   # 1: Up
    [ 0, -1,  1],   # 2: Down
    [-1,  0,  1],   # 3: Left
    [ 1,  0,  1],   # 4: Right
    [-1,  1,  1],   # 5: Up-Left
    [ 1,  1,  1],   # 6: Up-Right
    [-1, -1,  1],   # 7: Down-Left
    [ 1, -1,  1],   # 8: Down-Right
], dtype=torch.float32)

DIRECTION_VECTORS = F.normalize(_RAW_VECTORS, dim=1)


def _build_penalty_matrix():
    """Build 9x9 angular penalty matrix from direction dot products.

    penalty[i][j] = 1 - dot(v_i, v_j)
        Same direction:     0.0
        Adjacent cardinal:  ~0.29
        Adjacent diagonal:  ~0.18
        Opposite-ish:       ~1.0
    """
    dots = DIRECTION_VECTORS @ DIRECTION_VECTORS.T
    return (1.0 - dots).clamp(0.0, 1.0)


class MaskedCrossEntropyLoss(nn.Module):
    """Standard cross-entropy ignoring transparent pixels (target=-1)."""

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    def forward(self, logits, targets):
        return self.ce(logits, targets)


class BalancedCrossEntropyLoss(nn.Module):
    """Cross-entropy with dynamic inverse-frequency class weights per batch.

    Prevents the model from predicting 'forward' for every pixel by
    up-weighting rare directions and down-weighting common ones.
    """

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        mask = targets != IGNORE_INDEX
        valid_targets = targets[mask]

        if valid_targets.numel() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        # Inverse frequency weights
        counts = torch.zeros(NUM_CLASSES, device=logits.device)
        for c in range(NUM_CLASSES):
            counts[c] = (valid_targets == c).sum().float()

        total = counts.sum()
        weights = torch.zeros_like(counts)
        present = counts > 0
        weights[present] = total / (NUM_CLASSES * counts[present])

        return F.cross_entropy(logits, targets, weight=weights,
                               ignore_index=IGNORE_INDEX)


class DirectionAwareLoss(nn.Module):
    """Balanced cross-entropy plus an angular penalty term.

    Combines inverse-frequency class weighting (to prevent the model from
    spamming the dominant 'forward' class) with a 9x9 angular penalty matrix
    built from dot products of the 3D normal direction vectors.

    total_loss = balanced_CE + penalty_weight * mean_angular_penalty
    """

    def __init__(self, penalty_weight=0.5):
        super().__init__()
        self.penalty_weight = penalty_weight
        self.register_buffer('penalty_matrix', _build_penalty_matrix())

    def forward(self, logits, targets):
        mask = targets != IGNORE_INDEX
        if not mask.any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        # Dynamic inverse-frequency class weights
        valid_targets = targets[mask]
        counts = torch.zeros(NUM_CLASSES, device=logits.device)
        for c in range(NUM_CLASSES):
            counts[c] = (valid_targets == c).sum().float()
        total = counts.sum()
        weights = torch.zeros_like(counts)
        present = counts > 0
        weights[present] = total / (NUM_CLASSES * counts[present])

        ce_loss = F.cross_entropy(logits, targets, weight=weights,
                                  ignore_index=IGNORE_INDEX)

        # Softmax probabilities over the 9 classes
        probs = F.softmax(logits, dim=1)  # (B, 9, H, W)

        # Flatten to (N_valid, 9)
        B, C, H, W = probs.shape
        probs_flat = probs.permute(0, 2, 3, 1).reshape(-1, C)
        valid_probs = probs_flat[mask.reshape(-1)]

        # For each valid pixel look up the penalty row for its true class
        target_penalties = self.penalty_matrix[valid_targets]  # (N, 9)

        # Expected angular penalty = sum_c  prob(c) * penalty(c, true_class)
        angular_loss = (valid_probs * target_penalties).sum(dim=1).mean()

        return ce_loss + self.penalty_weight * angular_loss


def get_loss_fn(name='balanced', **kwargs):
    """Factory function.

    Args:
        name: 'masked', 'balanced', or 'direction'
    Returns:
        nn.Module
    """
    factories = {
        'masked': MaskedCrossEntropyLoss,
        'balanced': BalancedCrossEntropyLoss,
        'direction': DirectionAwareLoss,
    }
    if name not in factories:
        raise ValueError(f"Unknown loss '{name}'. Choose from: {list(factories.keys())}")
    return factories[name](**kwargs)


if __name__ == '__main__':
    print("=== Loss Function Verification ===\n")

    P = _build_penalty_matrix()
    names = ['F', 'U', 'D', 'L', 'R', 'UL', 'UR', 'DL', 'DR']

    print("Angular penalty matrix (1 - dot product):")
    print(f"{'':>4}", end='')
    for n in names:
        print(f"{n:>6}", end='')
    print()
    for i, ni in enumerate(names):
        print(f"{ni:>4}", end='')
        for j in range(9):
            print(f"{P[i,j]:6.3f}", end='')
        print()
    print()

    assert torch.allclose(P, P.T), "Penalty matrix not symmetric!"
    print("Penalty matrix is symmetric")

    assert torch.allclose(P.diag(), torch.zeros(9), atol=1e-6), "Diagonal not zero!"
    print("Diagonal entries are zero")

    print(f"Up<->Down penalty:     {P[1, 2].item():.3f}  (expect ~1.0)")
    print(f"Up<->Up-Left penalty:  {P[1, 5].item():.3f}  (expect ~0.18)")
    print(f"Forward<->Up penalty:  {P[0, 1].item():.3f}  (expect ~0.29)")
    print()

    # Smoke-test all three losses
    torch.manual_seed(42)
    B, H, W = 2, 16, 16
    logits = torch.randn(B, 9, H, W, requires_grad=True)
    targets = torch.randint(-1, 9, (B, H, W))

    for lname in ['masked', 'balanced', 'direction']:
        fn = get_loss_fn(lname)
        loss = fn(logits, targets)
        loss.backward(retain_graph=True)
        print(f"  {lname:>12} loss = {loss.item():.4f}  grad OK")

    print("\nAll checks passed.")
