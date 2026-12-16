"""Rendered-sphere comparison: what the log-RMSE numbers look like in an image.

    python experiments/06_render_spheres.py                       # all materials, both lights
    python experiments/06_render_spheres.py --materials nickel --res 192

Scene: a unit sphere seen by an orthographic camera along +z, lit by one directional light of unit
irradiance. Pixel radiance = f(wi, wo) * cos(theta_i), RGB as stored by MERL. Two lights:
    front   : 30 deg from the view direction  (highlight inside the disc, theta_d = 15 deg)
    grazing : 120 deg from the view direction (lit crescent, theta_d = 60 deg: Fresnel region)
Ground truth: the MERL table with its official nearest-bin lookup. Every model is evaluated at
the exact (theta_h, theta_d, phi_d) of each pixel. Tone mapping (shared by every model): exposure k
from the ground truth (its 90th-percentile lit pixel -> 1), Reinhard x / (1 + x) so that both the
highlight and the dim glossy tail stay visible, then gamma 1/2.2.

Models (seed 0): for n = 1024 the configuration with the lowest validation error in results/runs_*.csv
is refitted from its stored constructor hyper-parameters (as in 04_slice_comparison.py). Large-sample
models are not refitted: MLP (n = all) loads the best weights from its training checkpoint, Nystrom KRR
loads its saved coefficients; missing ones are skipped with a message.

Outputs (results/figures/render/, results/tables/):
    spheres_<light>.png   rows = materials, columns = truth + models, PSNR under each model
    errors_<light>.png    per-pixel |rendered - truth| (sRGB, mean over RGB)
    render_metrics.csv    PSNR (tone-mapped sRGB) and log-RMSE of radiance, per material x light x model
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from brdf.common import merl_io
from brdf.common.config import get_device, load_common, seed_everything
from brdf.common.dataset import BRDFData, Material
from brdf.common.features import from_log
from brdf.common.registry import get_model_class
from brdf.common.results import load_runs

LIGHTS = {"front": (30.0, 135.0), "grazing": (120.0, 180.0)}   # (angle from view, azimuth) in degrees
# (method, n, label): small-sample models are refitted, large-sample ones loaded
DEFAULT_MODELS = [("ggx", "1024", "GGX\nn=1024"), ("krr", "1024", "KRR\nn=1024"),
                  ("mlp", "1024", "MLP\nn=1024"), ("ggx_mlp", "1024", "GGX+MLP\nn=1024"),
                  ("mlp", "all", "MLP\nn=all"), ("nystrom", "all", "Nyström\nn=all")]


def short_hash(d: dict) -> str:          # same as experiments/run.py
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


# ---------------------------------------------------------------- geometry
def sphere(res: int):
    c = (np.arange(res) + 0.5) / res * 2 - 1
    x, y = np.meshgrid(c, -c)                                   # image rows go down, y goes up
    r2 = x**2 + y**2
    inside = r2 < 1.0
    n = np.stack([x, y, np.sqrt(np.clip(1 - r2, 0, None))], -1)[inside]
    return inside, n


def onb(n: np.ndarray):
    """Branchless orthonormal basis (Duff et al. 2017); the BRDF is isotropic, so any tangent works."""
    s = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (s + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + s * n[:, 0] ** 2 * a, s * b, -s * n[:, 0]], 1)
    bt = np.stack([b, s + n[:, 1] ** 2 * a, -n[:, 1]], 1)
    return t, bt


def light_dir(angle_deg: float, azim_deg: float) -> np.ndarray:
    a, p = np.radians(angle_deg), np.radians(azim_deg)
    return np.array([np.sin(a) * np.cos(p), np.sin(a) * np.sin(p), np.cos(a)])


def pixel_queries(n: np.ndarray, l: np.ndarray):
    """Local wi / wo per pixel -> lit mask, half/diff angles, cos(theta_i)."""
    v = np.array([0.0, 0.0, 1.0])
    t, b = onb(n)
    loc = lambda d: np.stack([t @ d, b @ d, n @ d], 1)
    wi, wo = loc(l), loc(v)
    lit = (wi[:, 2] > 0) & (wo[:, 2] > 0)
    ang = merl_io.in_out_to_half_diff(wi[lit], wo[lit])
    return lit, ang, wi[lit, 2]


# ---------------------------------------------------------------- models
def load_model(method, n, mat, runs, cfg, device):
    r = runs[(runs.material == mat.name) & (runs.method == method) & (runs.n == n) & (runs.seed == 0)]
    if r.empty:
        print(f"  [skip] no {method} n={n} result for {mat.name}")
        return None, None
    r = r.sort_values("val_log_rmse").iloc[0]
    extra = json.loads(r["extra"])
    hp = dict(extra["init_hparams"])
    if method not in ("ggx", "ggx2"):
        hp["device"] = device
    Model = get_model_class(method)
    ck_dir = Path(cfg["paths"]["ckpt_dir"]) / method / mat.name / r["variant"]
    if n != "all":
        seed_everything(0)
        model = Model(**hp)
        model.fit(mat.train(int(n), 0), mat.val())
    elif method == "mlp":
        from brdf.learned.neural.mlp import build_mlp
        ck = ck_dir / f"nall_s0_{short_hash(extra['chosen'])}.pt"
        if not ck.exists():
            print(f"  [skip] {ck} not found (copy it from the machine that trained it)")
            return None, None
        model = Model(**hp)
        tr = mat.train("all", 0)
        model.y_mean, model.y_std = tr.y.mean(0), tr.y.std(0) + 1e-8
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.net = build_mlp(hp["width"], hp["depth"]).to(model.device)
        model.net.load_state_dict(s["best_state"] or s["net"])
    elif method == "nystrom":
        ck = ck_dir / f"nall_s0_{short_hash(extra['chosen'])}.pt"
        if not ck.exists():
            print(f"  [skip] {ck} not found")
            return None, None
        model = Model.load(ck, device=device)
    else:
        print(f"  [skip] {method} n=all: no saved model")
        return None, None
    test = mat.test()
    t = float(np.sqrt(np.mean((model.predict(test) - test.y) ** 2)))
    print(f"  {mat.name} {method}/{r['variant']} n={n}: test log-RMSE {t:.4f} (table {r['log_rmse']:.4f})")
    return model, r["variant"]


# ---------------------------------------------------------------- images
def tonemap(rad: np.ndarray, k: float) -> np.ndarray:
    x = np.clip(rad * k, 0, None)
    return (x / (1 + x)) ** (1 / 2.2)


def to_image(vals: np.ndarray, inside: np.ndarray, lit: np.ndarray, bg=0.0) -> np.ndarray:
    img = np.full(inside.shape + vals.shape[1:], bg, dtype=np.float64)
    full = np.zeros((inside.sum(),) + vals.shape[1:])
    full[lit] = vals
    img[inside] = full
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="*")
    ap.add_argument("--lights", nargs="*", default=list(LIGHTS))
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_common()
    device = get_device(args.device)
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "figures" / "render"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(res)
    runs["n"] = runs["n"].astype(str)
    mats = args.materials or cfg["materials"]
    inside, normals = sphere(args.res)

    images = {}                    # (material, light) -> {label: image}
    errors = {}
    psnr = {}                      # (material, light, label) -> dB
    rows = []
    for mat_name in mats:
        mat = Material(mat_name, cfg)
        models = []
        for method, n, label in DEFAULT_MODELS:
            m, variant = load_model(method, n, mat, runs, cfg, device)
            if m is not None:
                models.append((label, method, variant, n, m))
        for light in args.lights:
            lit, ang, cos_i = pixel_queries(normals, light_dir(*LIGHTS[light]))
            idx = merl_io.angles_to_index(ang[:, 0], ang[:, 1], ang[:, 2])
            gt = np.clip(mat.table[idx], 0, None) * cos_i[:, None]
            ok = mat.valid[idx]                               # pixels whose MERL cell is measured
            lum = gt[ok] @ np.array([0.2126, 0.7152, 0.0722])
            k = 1.0 / np.percentile(lum, 90)
            tm_gt = tonemap(gt, k)
            imgs = {"MERL\n(truth)": to_image(tm_gt, inside, lit)}
            errs = {}
            q = BRDFData(idx=idx, angles=ang, f=np.zeros((len(ang), 3)), eps=mat.eps)
            for label, method, variant, n, m in models:
                rad = from_log(m.predict(q), mat.eps) * cos_i[:, None]
                tm = tonemap(rad, k)
                imgs[label] = to_image(tm, inside, lit)
                e = np.abs(tm - tm_gt).mean(1)
                errs[label] = to_image(e, inside, lit)
                mse = np.mean((tm[ok] - tm_gt[ok]) ** 2)
                d = 1e-3 * np.median(gt[ok])
                psnr[(mat_name, light, label)] = 10 * np.log10(1.0 / mse)
                rows.append({"material": mat_name, "light": light, "method": method, "variant": variant,
                             "n": n, "psnr_srgb": 10 * np.log10(1.0 / mse),
                             "log_rmse_radiance": float(np.sqrt(np.mean((np.log(rad[ok] + d) - np.log(gt[ok] + d)) ** 2))),
                             "lit_pixels": int(ok.sum())})
                print(f"    {light:8s} {label.replace(chr(10), ' '):18s} PSNR {rows[-1]['psnr_srgb']:.1f} dB")
            images[(mat_name, light)] = imgs
            errors[(mat_name, light)] = errs

    # ---------------------------------------------------------------- figures
    for light in args.lights:
        for kind, store in (("spheres", images), ("errors", errors)):
            labels = (["MERL\n(truth)"] if kind == "spheres" else []) + \
                [lab for _, _, lab in DEFAULT_MODELS if any(lab in store[(m, light)] for m in mats)]
            fig, axes = plt.subplots(len(mats), len(labels), figsize=(1.45 * len(labels), 1.55 * len(mats) + 0.3),
                                     squeeze=False)
            for i, mat_name in enumerate(mats):
                for j, lab in enumerate(labels):
                    ax = axes[i, j]
                    im = store[(mat_name, light)].get(lab)
                    if im is not None:
                        if kind == "spheres":
                            ax.imshow(im, interpolation="nearest")
                        else:
                            h = ax.imshow(im, cmap="magma", vmin=0, vmax=0.2, interpolation="nearest")
                    ax.set_xticks([]); ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_visible(False)
                    if i == 0:
                        ax.set_title(lab, fontsize=8)
                    if (mat_name, light, lab) in psnr:
                        ax.set_xlabel(f"{psnr[(mat_name, light, lab)]:.1f} dB", fontsize=7, labelpad=2)
                    if j == 0:
                        ax.set_ylabel(mat_name.replace("-metallic-paint", "\nmetallic-paint"), fontsize=8)
            a, _ = LIGHTS[light]
            fig.suptitle(f"{'Rendered spheres; PSNR below' if kind == 'spheres' else '|render − truth| after tone mapping; PSNR below'}: "
                         f"{light} light ({a:.0f}° from view), seed 0", fontsize=9)
            fig.tight_layout(rect=(0, 0, 0.9 if kind == "errors" else 1, 1))
            if kind == "errors":
                cax = fig.add_axes([0.915, 0.2, 0.015, 0.6])
                fig.colorbar(h, cax=cax, label="mean |Δ| over RGB")
            fig.savefig(out_dir / f"{kind}_{light}.png", dpi=200, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    df = pd.DataFrame(rows)
    tab = res / "tables"
    tab.mkdir(exist_ok=True)
    df.to_csv(tab / "render_metrics.csv", index=False)
    print(df.pivot_table(index=["material", "method", "n"], columns="light", values="psnr_srgb").round(1))
    print(f"figures -> {out_dir}")


if __name__ == "__main__":
    main()
