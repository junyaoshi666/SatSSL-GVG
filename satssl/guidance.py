"""Ground-view guidance objective for matched ground/satellite representation batches."""

from __future__ import annotations

import torch

import torch.nn.functional as F


def neighbor_distribution_batched(states: torch.Tensor, tau: float = 0.10) -> torch.Tensor:
    """states: [S, B, D] -> [S, B, B] per-state softmax neighborhood."""
    states = F.normalize(states.float(), dim=-1)
    logits = torch.bmm(states, states.transpose(1, 2)) / tau
    eye = torch.eye(states.shape[1], dtype=torch.bool, device=states.device)
    logits = logits.masked_fill(eye, -torch.inf)
    probabilities = torch.softmax(logits, dim=2)
    if not torch.isfinite(probabilities).all():
        raise AssertionError("Non-finite neighbor distribution")
    return probabilities


def teacher_cost_batched(states: torch.Tensor) -> torch.Tensor:
    states = F.normalize(states.float(), dim=-1).detach()
    return ((1.0 - torch.bmm(states, states.transpose(1, 2))) / 2.0).clamp(0.0, 1.0)


def support_without_anchor_batched(
    probabilities: torch.Tensor, cost: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """probabilities/cost: [S, B, B] -> marginals [S, B, B-1], support_cost [S, B, B-1, B-1]."""
    S, B = probabilities.shape[:2]
    indices = torch.arange(B, device=probabilities.device).expand(B, B)
    keep = ~torch.eye(B, dtype=torch.bool, device=probabilities.device)
    support = indices[keep].reshape(B, B - 1)  # [B, B-1], shared across S
    marginals = probabilities.gather(2, support.expand(S, B, B - 1))
    marginals = marginals / marginals.sum(dim=2, keepdim=True).clamp_min(1e-12)
    rows = support[:, :, None].expand(B, B - 1, B - 1)
    columns = support[:, None, :].expand(B, B - 1, B - 1)
    costs = cost[:, rows, columns]  # [S, B, B-1, B-1]
    return marginals, costs


def batched_sinkhorn_ot(
    a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor,
    epsilon: float = 0.05, max_iter: int = 100,
) -> torch.Tensor:
    """a,b: [N, K] marginals, cost: [N, K, K] -> OT value [N]."""
    a = (a.float() / a.float().sum(dim=1, keepdim=True)).clamp_min(1e-12)
    b = (b.float() / b.float().sum(dim=1, keepdim=True)).clamp_min(1e-12)
    a, b, cost = a / a.sum(dim=1, keepdim=True), b / b.sum(dim=1, keepdim=True), cost.float()
    log_a, log_b = a.log(), b.log()
    log_kernel = -cost / epsilon
    log_u, log_v = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(max_iter):
        log_u = log_a - torch.logsumexp(log_kernel + log_v[:, None, :], dim=2)
        log_v = log_b - torch.logsumexp(log_kernel + log_u[:, :, None], dim=1)
    coupling = torch.exp(log_u[:, :, None] + log_kernel + log_v[:, None, :])
    product = a[:, :, None] * b[:, None, :]
    kl = (coupling * (coupling.clamp_min(1e-30).log() - product.clamp_min(1e-30).log())).sum(dim=(1, 2))
    value = (coupling * cost).sum(dim=(1, 2)) + epsilon * kl
    return value


def batched_sinkhorn_divergence(
    a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor,
    epsilon: float = 0.05, max_iter: int = 100,
) -> torch.Tensor:
    cross = batched_sinkhorn_ot(a, b, cost, epsilon, max_iter)
    aa = batched_sinkhorn_ot(a, a, cost, epsilon, max_iter)
    bb = batched_sinkhorn_ot(b, b, cost, epsilon, max_iter)
    return cross - 0.5 * aa - 0.5 * bb


def sinkhorn_per_state_losses(
    ground_states: torch.Tensor,
    satellite_states: torch.Tensor,
    reliability: torch.Tensor,
    tau: float = 0.10,
    epsilon: float = 0.05,
) -> torch.Tensor:
    """Return the anchor-weighted mean for each state; feature dimensions may differ."""
    if ground_states.ndim != 3 or satellite_states.ndim != 3:
        raise ValueError("Expected 3D [B,S,D] Ground/Satellite states")
    if ground_states.shape[0] != satellite_states.shape[0]:
        raise ValueError("Ground/Satellite batch B mismatch")
    if ground_states.shape[1] != satellite_states.shape[1]:
        raise ValueError("Ground/Satellite state count S mismatch")
    B = ground_states.shape[0]
    reliability = reliability.float()
    ground = ground_states.permute(1, 0, 2).contiguous()        # [S,B,D_p]
    satellite = satellite_states.permute(1, 0, 2).contiguous()  # [S,B,D_s]
    teacher_probability = neighbor_distribution_batched(ground, tau)      # [S,B,B]
    student_probability = neighbor_distribution_batched(satellite, tau)  # [S,B,B]
    cost = teacher_cost_batched(ground)                                   # [S,B,B]
    p, support_cost = support_without_anchor_batched(teacher_probability, cost)
    q, _ = support_without_anchor_batched(student_probability, cost)
    K = B - 1
    p_flat = p.reshape(-1, K)
    q_flat = q.reshape(-1, K)
    cost_flat = support_cost.reshape(-1, K, K)
    anchor = batched_sinkhorn_divergence(q_flat, p_flat, cost_flat, epsilon).reshape(-1, B)  # [S,B]
    losses = (anchor * reliability[None, :]).sum(dim=1) / reliability.sum().clamp_min(1e-12)  # [S]
    return losses


def ground_loss(ground, satellite):
    """Return the scalar loss for matched, unmasked ground and satellite embeddings."""
    return sinkhorn_per_state_losses(
        ground[:, None].float(),
        satellite[:, None].float(),
        torch.ones(len(ground), device=ground.device),
        tau=0.1,
        epsilon=0.05,
    )[0]
