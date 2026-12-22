"""3x4 zoom comparison generator and CLI benchmark runner for Arch B-Hybrid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wet_hybrid_b.metrics import compute_hf_metrics
from wet_hybrid_b.pipeline import run_arch_b_hybrid
from wet_wash_d import compute_zone_maes


def evaluate_prediction(
    target_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    border_crop: tuple[int, int, int, int],
) -> dict:
    """Compute apples-to-apples full, interior, zone, and HF metrics."""
    h, w = target_rgb.shape[:2]
    bl, bt, br, bb = border_crop
    t_f = target_rgb.astype(np.float32)
    p_f = pred_rgb.astype(np.float32)
    diff = t_f - p_f
    full_mae = float(np.abs(diff).mean())
    full_rmse = float(np.sqrt((diff * diff).mean()))

    if any(v > 0 for v in border_crop):
        t_in = target_rgb[bt : h - bb, bl : w - br]
        p_in = pred_rgb[bt : h - bb, bl : w - br]
    else:
        t_in, p_in = target_rgb, pred_rgb
    in_diff = t_in.astype(np.float32) - p_in.astype(np.float32)
    in_mae = float(np.abs(in_diff).mean())

    return {
        "full_mae": round(full_mae, 3),
        "interior_mae": round(in_mae, 3),
        "full_rmse": round(full_rmse, 3),
        "zones": compute_zone_maes(target_rgb, p_f),
        "hf": compute_hf_metrics(t_in, p_in),
    }


def build_comparison_grid(
    target_path: Path,
    v4_path: Path,
    arch_d_path: Path,
    hybrid_path: Path,
    out_path: Path,
    *,
    border_crop: tuple[int, int, int, int] = (4, 6, 4, 7),
) -> dict:
    """Build 3x4 zoom comparison PNG: Target | Arch B v4 | Arch D (v2.2) | Arch B-Hybrid."""
    t_im = Image.open(target_path).convert("RGB")
    v4_im = Image.open(v4_path).convert("RGB").resize(t_im.size, Image.Resampling.LANCZOS)
    ad_im = Image.open(arch_d_path).convert("RGB").resize(t_im.size, Image.Resampling.LANCZOS)
    hy_im = Image.open(hybrid_path).convert("RGB").resize(t_im.size, Image.Resampling.LANCZOS)

    t_np = np.asarray(t_im, dtype=np.uint8)
    m_v4 = evaluate_prediction(t_np, np.asarray(v4_im, dtype=np.uint8), border_crop)
    m_ad = evaluate_prediction(t_np, np.asarray(ad_im, dtype=np.uint8), border_crop)
    m_hy = evaluate_prediction(t_np, np.asarray(hy_im, dtype=np.uint8), border_crop)

    cols = [
        ("Target (Turner 337499)", t_im),
        (
            f"Arch B v4 | MAE {m_v4['full_mae']:.2f} (in {m_v4['interior_mae']:.2f}) | HF {m_v4['hf']['hf_grad_ratio']:.2f} / r={m_v4['hf']['hf_grad_corr']:.2f}",
            v4_im,
        ),
        (
            f"Arch D v2.2 | MAE {m_ad['full_mae']:.2f} (in {m_ad['interior_mae']:.2f}) | HF {m_ad['hf']['hf_grad_ratio']:.2f} / r={m_ad['hf']['hf_grad_corr']:.2f}",
            ad_im,
        ),
        (
            f"Arch B-Hybrid | MAE {m_hy['full_mae']:.2f} (in {m_hy['interior_mae']:.2f}) | HF {m_hy['hf']['hf_grad_ratio']:.2f} / r={m_hy['hf']['hf_grad_corr']:.2f}",
            hy_im,
        ),
    ]

    w, h = t_im.size
    crop_sky = (15, 10, min(w, 325), min(h, 205))
    crop_lake = (150, 175, min(w, 585), min(h, 382))

    def _fit_panel(im: Image.Image) -> Image.Image:
        return im.resize((w, h), Image.Resampling.NEAREST)

    rows = [
        ("Full", [im for _lbl, im in cols]),
        ("Zoom Sky+Mtn (2x)", [_fit_panel(im.crop(crop_sky)) for _lbl, im in cols]),
        ("Zoom Lake+FG (2x)", [_fit_panel(im.crop(crop_lake)) for _lbl, im in cols]),
    ]

    pad = 12
    hdr_h = 34
    row_lbl_h = 22
    total_w = len(cols) * w + (len(cols) + 1) * pad
    total_h = hdr_h + len(rows) * (row_lbl_h + h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for ci, (lbl, _im) in enumerate(cols):
        x = pad + ci * (w + pad)
        draw.text((x + 4, 10), lbl, fill=(238, 238, 238))

    y = hdr_h
    for r_lbl, panels in rows:
        draw.text((pad + 4, y + 3), r_lbl, fill=(210, 210, 215))
        y += row_lbl_h
        for ci, panel in enumerate(panels):
            x = pad + ci * (w + pad)
            canvas.paste(panel, (x, y))
        y += h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return {"v4": m_v4, "arch_d": m_ad, "hybrid": m_hy}


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Run Arch B-Hybrid benchmark on watercolor target.")
    parser.add_argument("--src", type=Path, default=root / "output/met-study/337499.jpg")
    parser.add_argument("--out", type=Path, default=root / "output/arch_b_hybrid/watercolor")
    parser.add_argument("--v4", type=Path, default=root / "output/arch_b_v4/watercolor/compact_preview.png")
    parser.add_argument("--arch-d", type=Path, default=root / "output/arch_b_pro_v2_2/watercolor/final_preview.png")
    args = parser.parse_args()

    report = run_arch_b_hybrid(args.src, args.out)
    print(f"=== Arch B-Hybrid Complete ({report['seconds']}s) ===")
    print(
        f"Ops: {report['final_ops']} (visible marks: {report['visible_mark_count']}) | "
        f"MAE: {report['final_mae']} (interior: {report['interior_mae']}) | "
        f"RMSE: {report['final_rmse']} | replay_max_diff: {report['replay_max_diff']}"
    )
    print("Layers:", report["layer_counts"])
    print("Zones:", report["zones"])
    print("HF (interior):", report["hf_metrics_interior"])
    print("Refit:", report["refit"])
    print("Regrow:", report.get("regrow"))

    if args.v4.exists() and args.arch_d.exists():
        cmp_path = args.out / "compare_arch_b_hybrid.png"
        cmp_metrics = build_comparison_grid(
            args.src,
            args.v4,
            args.arch_d,
            args.out / "final_preview.png",
            cmp_path,
            border_crop=tuple(report["border_crop"]),
        )
        print(f"\nComparison saved -> {cmp_path}")
        print(
            "\n| Method | Full MAE | In MAE | RMSE | Sky | Mtn | Lake | FG | MS-SSIM | Orient | HF Ratio | HF Corr |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key, name in (("v4", "Arch B v4"), ("arch_d", "Arch D v2.2"), ("hybrid", "Arch B-Hybrid")):
            m = cmp_metrics[key]
            z = m["zones"]
            hf = m["hf"]
            print(
                f"| {name} | {m['full_mae']:.3f} | {m['interior_mae']:.3f} | {m['full_rmse']:.3f} | "
                f"{z['sky_mae']:.3f} | {z['mountain_mae']:.3f} | {z['lake_mae']:.3f} | {z['foreground_mae']:.3f} | "
                f"{hf['ms_ssim']:.4f} | {hf['orient_align']:.4f} | {hf['hf_grad_ratio']:.4f} | {hf['hf_grad_corr']:.4f} |"
            )


if __name__ == "__main__":
    main()
