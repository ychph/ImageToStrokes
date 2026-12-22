"""High-frequency gradient metrics, anti-blur candidate scoring, and differentiable HF loss."""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np


def compute_ms_ssim(target_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Fast 3-scale luminance MS-SSIM in [0, 1] using pure NumPy + OpenCV."""
    tg = cv.cvtColor(target_rgb.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(np.float32)
    pg = cv.cvtColor(pred_rgb.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    weights = (0.28, 0.42, 0.30)
    score = 0.0
    w_sum = 0.0
    cur_t, cur_p = tg, pg
    for wt in weights:
        if min(cur_t.shape[:2]) < 16:
            break
        mu_t = cv.GaussianBlur(cur_t, (0, 0), 1.5)
        mu_p = cv.GaussianBlur(cur_p, (0, 0), 1.5)
        sig_t2 = np.maximum(0.0, cv.GaussianBlur(cur_t * cur_t, (0, 0), 1.5) - mu_t * mu_t)
        sig_p2 = np.maximum(0.0, cv.GaussianBlur(cur_p * cur_p, (0, 0), 1.5) - mu_p * mu_p)
        sig_tp = cv.GaussianBlur(cur_t * cur_p, (0, 0), 1.5) - mu_t * mu_p
        ssim_map = ((2.0 * mu_t * mu_p + c1) * (2.0 * sig_tp + c2)) / (
            (mu_t * mu_t + mu_p * mu_p + c1) * (sig_t2 + sig_p2 + c2)
        )
        score += wt * float(ssim_map.mean())
        w_sum += wt
        h, w = cur_t.shape[:2]
        cur_t = cv.resize(cur_t, (w // 2, h // 2), interpolation=cv.INTER_AREA)
        cur_p = cv.resize(cur_p, (w // 2, h // 2), interpolation=cv.INTER_AREA)
    return round(float(score / max(1e-6, w_sum)), 4)


def compute_orientation_alignment(target_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Coherence-weighted structure-tensor orientation alignment cos^2(dtheta) in [0, 1]."""
    def _tensor(rgb: np.ndarray):
        g = cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(np.float32)
        g_sm = cv.GaussianBlur(g, (0, 0), 1.4)
        gy, gx = np.gradient(g_sm)
        jxx = cv.GaussianBlur(gx * gx, (0, 0), 3.5)
        jxy = cv.GaussianBlur(gx * gy, (0, 0), 3.5)
        jyy = cv.GaussianBlur(gy * gy, (0, 0), 3.5)
        tmp = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
        lam1 = 0.5 * (jxx + jyy + tmp)
        lam2 = 0.5 * (jxx + jyy - tmp)
        coh = np.clip((lam1 - lam2) / (lam1 + lam2 + 1e-4), 0.0, 1.0)
        ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
        return ang, coh, np.hypot(gx, gy)

    ang_t, coh_t, mag_t = _tensor(target_rgb)
    ang_p, _coh_p, _mag_p = _tensor(pred_rgb)
    w = coh_t * np.minimum(mag_t, float(np.percentile(mag_t, 95)) + 1e-3)
    w_sum = float(w.sum())
    if w_sum < 1e-4:
        return 0.0
    align = np.cos(ang_t - ang_p) ** 2
    return round(float((w * align).sum() / w_sum), 4)


def compute_hf_metrics(target_rgb: np.ndarray, pred_rgb: np.ndarray) -> dict:
    """Compute interior high-frequency gradient ratio, correlation, std ratio, MS-SSIM, and orientation."""
    tg = cv.cvtColor(target_rgb.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(np.float32)
    pg = cv.cvtColor(pred_rgb.astype(np.uint8), cv.COLOR_RGB2GRAY).astype(np.float32)

    t_gx = cv.Sobel(tg, cv.CV_32F, 1, 0, ksize=3) / 4.0
    t_gy = cv.Sobel(tg, cv.CV_32F, 0, 1, ksize=3) / 4.0
    p_gx = cv.Sobel(pg, cv.CV_32F, 1, 0, ksize=3) / 4.0
    p_gy = cv.Sobel(pg, cv.CV_32F, 0, 1, ksize=3) / 4.0

    t_mag = np.hypot(t_gx, t_gy)
    p_mag = np.hypot(p_gx, p_gy)

    ratio = float(p_mag.mean() / max(1e-5, float(t_mag.mean())))
    tm = t_mag - float(t_mag.mean())
    pm = p_mag - float(p_mag.mean())
    denom = math.sqrt(float((tm * tm).sum()) * float((pm * pm).sum()))
    corr = float((tm * pm).sum() / max(1e-6, denom))

    t_mean = cv.GaussianBlur(tg, (0, 0), 1.5)
    p_mean = cv.GaussianBlur(pg, (0, 0), 1.5)
    t_var = np.maximum(0.0, cv.GaussianBlur(tg * tg, (0, 0), 1.5) - t_mean * t_mean)
    p_var = np.maximum(0.0, cv.GaussianBlur(pg * pg, (0, 0), 1.5) - p_mean * p_mean)
    std_ratio = float(np.sqrt(p_var).mean() / max(1e-5, float(np.sqrt(t_var).mean())))

    return {
        "hf_grad_ratio": round(ratio, 4),
        "hf_grad_corr": round(corr, 4),
        "hf_std_ratio": round(std_ratio, 4),
        "ms_ssim": compute_ms_ssim(target_rgb, pred_rgb),
        "orient_align": compute_orientation_alignment(target_rgb, pred_rgb),
    }


def patch_grad_mag(rgb_f32: np.ndarray) -> np.ndarray:
    """Fast finite-difference luminance gradient magnitude on (H-1, W-1)."""
    if rgb_f32.shape[0] < 2 or rgb_f32.shape[1] < 2:
        return np.zeros((0, 0), dtype=np.float32)
    g = 0.299 * rgb_f32[:, :, 0] + 0.587 * rgb_f32[:, :, 1] + 0.114 * rgb_f32[:, :, 2]
    gx = g[:-1, 1:] - g[:-1, :-1]
    gy = g[1:, :-1] - g[:-1, :-1]
    return np.sqrt(gx * gx + gy * gy + 1e-6).astype(np.float32)


def full_grad_mag(rgb_f32: np.ndarray) -> np.ndarray:
    """Same-size (H, W) gradient magnitude map for energy-weighted spatial allocation."""
    h, w = rgb_f32.shape[:2]
    out = np.zeros((h, w), dtype=np.float32)
    if h >= 2 and w >= 2:
        out[:-1, :-1] = patch_grad_mag(rgb_f32)
        out[-1, :] = out[-2, :]
        out[:, -1] = out[:, -2]
    return out


def anti_blur_score(
    pixel_gain: float,
    old_sub: np.ndarray,
    new_sub: np.ndarray,
    target_grad_sub: np.ndarray | None,
    *,
    lambda_hf: float = 0.0,
    old_grad_sub: np.ndarray | None = None,
) -> float:
    """Combine L2 pixel gain with phase-tolerant gradient-magnitude matching gain.

    Enforces a safety floor on ``pixel_gain`` so HF matching never accepts
    color-destroying candidates.
    """
    if lambda_hf <= 0.0 or target_grad_sub is None or target_grad_sub.size == 0:
        return float(pixel_gain)
    g_old = old_grad_sub if old_grad_sub is not None else patch_grad_mag(old_sub)
    g_new = patch_grad_mag(new_sub)
    if g_old.shape != target_grad_sub.shape or g_new.shape != target_grad_sub.shape:
        return float(pixel_gain)
    hf_gain = 3.0 * float(((target_grad_sub - g_old) ** 2 - (target_grad_sub - g_new) ** 2).sum())
    hf_term = float(lambda_hf) * hf_gain
    # Safety guard: allow only tiny pixel_gain slack when HF gain is strongly positive
    if pixel_gain < -0.15 * max(0.0, hf_term):
        return -1.0
    return float(pixel_gain + hf_term)


def hf_grad_loss_and_grad(
    img_01: np.ndarray,
    target_mag_01: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Differentiable finite-difference gradient-magnitude MSE loss and exact dL/dI.

    ``img_01`` has shape ``(H, W, 3)`` in ``[0, 1]``; ``target_mag_01`` has shape
    ``(H-1, W-1)`` computed by ``patch_grad_mag(target_01)`` with the same ``eps``.
    """
    h, w = img_01.shape[:2]
    if h < 2 or w < 2:
        return 0.0, np.zeros_like(img_01, dtype=np.float32)

    g = (
        0.299 * img_01[:, :, 0]
        + 0.587 * img_01[:, :, 1]
        + 0.114 * img_01[:, :, 2]
    ).astype(np.float32)
    gx = g[:-1, 1:] - g[:-1, :-1]
    gy = g[1:, :-1] - g[:-1, :-1]
    mag = np.sqrt(gx * gx + gy * gy + eps).astype(np.float32)

    diff = mag - target_mag_01
    inv_n = 1.0 / float(diff.size)
    loss = float((diff * diff).sum()) * inv_n

    d_mag = (2.0 * inv_n) * diff
    inv_mag = 1.0 / mag
    d_gx = d_mag * (gx * inv_mag)
    d_gy = d_mag * (gy * inv_mag)

    d_g = np.zeros((h, w), dtype=np.float32)
    d_g[:-1, 1:] += d_gx
    d_g[:-1, :-1] -= d_gx
    d_g[1:, :-1] += d_gy
    d_g[:-1, :-1] -= d_gy

    d_img = np.empty_like(img_01, dtype=np.float32)
    d_img[:, :, 0] = 0.299 * d_g
    d_img[:, :, 1] = 0.587 * d_g
    d_img[:, :, 2] = 0.114 * d_g
    return loss, d_img


def local_texture_std(
    img_01: np.ndarray,
    *,
    hp_sigma: float = 1.6,
    env_sigma: float = 4.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Phase-invariant local high-pass texture standard deviation map on (H, W) in [0, 1].

    Computes ``sqrt(G_env((g - G_hp(g))^2) + eps)`` where ``g`` is luminance.
    Invariant to sub-window pixel phase of paper grain / granulation / dry-brush texture.
    """
    g = (
        0.299 * img_01[:, :, 0]
        + 0.587 * img_01[:, :, 1]
        + 0.114 * img_01[:, :, 2]
    ).astype(np.float32)
    mu = cv.GaussianBlur(g, (0, 0), hp_sigma, borderType=cv.BORDER_REFLECT)
    r = g - mu
    var = np.maximum(0.0, cv.GaussianBlur(r * r, (0, 0), env_sigma, borderType=cv.BORDER_REFLECT))
    return np.sqrt(var + eps).astype(np.float32)


def stat_texture_loss_and_grad(
    img_01: np.ndarray,
    target_tex_std_01: np.ndarray,
    *,
    hp_sigma: float = 1.6,
    env_sigma: float = 4.0,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Differentiable phase-invariant statistical texture loss and analytic dL/dI.

    Matches local high-pass luminance std ``s(I)`` against ``target_tex_std_01`` so
    Global Refit preserves and amplifies watercolor granulation & paper grain wherever
    the canvas is too smooth, without penalizing random pixel phase.
    """
    h, w = img_01.shape[:2]
    if h < 4 or w < 4:
        return 0.0, np.zeros_like(img_01, dtype=np.float32)

    g = (
        0.299 * img_01[:, :, 0]
        + 0.587 * img_01[:, :, 1]
        + 0.114 * img_01[:, :, 2]
    ).astype(np.float32)
    mu = cv.GaussianBlur(g, (0, 0), hp_sigma, borderType=cv.BORDER_REFLECT)
    r = g - mu
    var = np.maximum(0.0, cv.GaussianBlur(r * r, (0, 0), env_sigma, borderType=cv.BORDER_REFLECT))
    s = np.sqrt(var + eps).astype(np.float32)

    diff = s - target_tex_std_01
    n = float(h * w)
    loss = float((diff * diff).sum() / n)

    # Exact backprop through self-adjoint Gaussian filters:
    d_var = (diff / (n * s)).astype(np.float32)
    d_r = (2.0 * r * cv.GaussianBlur(d_var, (0, 0), env_sigma, borderType=cv.BORDER_REFLECT)).astype(np.float32)
    d_g = (d_r - cv.GaussianBlur(d_r, (0, 0), hp_sigma, borderType=cv.BORDER_REFLECT)).astype(np.float32)

    d_img = np.empty_like(img_01, dtype=np.float32)
    d_img[:, :, 0] = 0.299 * d_g
    d_img[:, :, 1] = 0.587 * d_g
    d_img[:, :, 2] = 0.114 * d_g
    return loss, d_img
