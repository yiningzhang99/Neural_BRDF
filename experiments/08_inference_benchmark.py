"""Inference cost: how fast can each representation be evaluated?

    python experiments/08_inference_benchmark.py              # CPU and (if present) GPU
    python experiments/08_inference_benchmark.py --devices cpu

Every model is timed on the same machine, in float32, from its own input representation, with the
inputs already on the device:
    MERL table   (θh, θd, φd) -> bin index -> gather from the 3 x 1.458 M table (nearest bin)
    GGX          (wi, wo) -> cosines -> Lambert + GGX lobe (8 parameters)
    MLP          encoded x (4 features) -> 2 hidden layers of width w
    KRR          encoded x -> RBF kernel against n stored points -> coefficients (n = 1024, 10k)
    Nyström      the same with m centres (m = 668: MLP w64 bytes; m = 4096)
Conversions from directions to half/difference angles and to features are not timed (they are the
same for every learned model and cheap next to the model). Evaluation cost does not depend on the
fitted values, so random parameters of the right shape are used; the GGX evaluator is checked
against the numpy implementation used for fitting.

Outputs: results/tables/inference_benchmark.csv / .md
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brdf.analytic.ggx import ggx_eval
from brdf.common.config import load_common
from brdf.learned.neural.mlp import build_mlp

MERL_CELLS = 90 * 90 * 180


# ------------------------------------------------------------------ evaluators (float32 torch)
def ggx_torch(p, wi, wo):
    """Lambert + one GGX lobe; p = [kd(3), ks(3), alpha, F0] physical. Mirrors brdf.analytic.ggx."""
    h = wi + wo
    h = h / h.norm(dim=1, keepdim=True)
    ci, co, ch = wi[:, 2].clamp(0, 1), wo[:, 2].clamp(0, 1), h[:, 2].clamp(0, 1)
    cd = (wi * h).sum(1).clamp(0, 1)
    kd, ks, a, f0 = p[0:3], p[3:6], p[6], p[7]
    a2 = a * a
    den = ch * ch * (a2 - 1) + 1
    D = a2 / (np.pi * den * den)
    gi = 2 / (ci + torch.sqrt(a2 + (1 - a2) * ci * ci))
    go = 2 / (co + torch.sqrt(a2 + (1 - a2) * co * co))
    F = f0 + (1 - f0) * (1 - cd) ** 5
    return kd / np.pi + ks * (D * gi * go * F / 4)[:, None]


def merl_lookup(table, ang):
    """Nearest-bin lookup as in BRDFRead.cpp; table (3, 90*90*180), ang (N, 3) in radians."""
    th, td, pd = ang[:, 0], ang[:, 1], ang[:, 2]
    ih = torch.sqrt(th / (np.pi / 2) * 90 * 90).floor().clamp(0, 89).long()   # sqrt warp on θh
    idd = (td / (np.pi / 2) * 90).floor().clamp(0, 89).long()
    ip = (torch.remainder(pd, np.pi) / np.pi * 180).floor().clamp(0, 179).long()
    return table[:, ip + 180 * (idd + 90 * ih)].T


def rbf_predict(x, C, coef, ls, chunk=4096):
    """k(x, C) @ coef with an RBF kernel, in query chunks (as a renderer would)."""
    out = torch.empty(len(x), coef.shape[1], device=x.device)
    g = -0.5 / (ls * ls)
    c2 = (C * C).sum(1)
    for s in range(0, len(x), chunk):
        xb = x[s:s + chunk]
        d2 = (xb * xb).sum(1, keepdim=True) + c2[None, :] - 2 * xb @ C.T
        out[s:s + chunk] = torch.exp(g * d2.clamp_min(0)) @ coef
    return out


# ------------------------------------------------------------------ timing
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_fn(fn, dev, min_time=0.3, max_reps=200):
    """Median wall time of fn() after 3 warm-up calls."""
    for _ in range(3):
        fn()
    sync(dev)
    ts = []
    t_end = time.perf_counter() + min_time
    while len(ts) < max_reps and (len(ts) < 5 or time.perf_counter() < t_end):
        t0 = time.perf_counter(); fn(); sync(dev); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="*", default=None)
    ap.add_argument("--batches", nargs="*", type=int, default=[1_000, 10_000, 100_000])
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: torch's)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    devs = args.devices or (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    cfg = load_common()
    res = Path(cfg["paths"]["results_dir"])
    g = torch.Generator().manual_seed(0)

    # GGX evaluator check against the numpy fitting code (typical nickel-like parameters)
    p_np = np.array([0.02, 0.02, 0.02, 0.5, 0.45, 0.4, 0.15, 0.9])
    wi = torch.randn(4096, 3, generator=g, dtype=torch.float64); wi[:, 2] = wi[:, 2].abs()
    wo = torch.randn(4096, 3, generator=g, dtype=torch.float64); wo[:, 2] = wo[:, 2].abs()
    wi, wo = wi / wi.norm(dim=1, keepdim=True), wo / wo.norm(dim=1, keepdim=True)
    from brdf.analytic.ggx import cosines
    ref = ggx_eval(p_np, *cosines(wi.numpy().copy(), wo.numpy().copy()))
    got = ggx_torch(torch.tensor(p_np), wi, wo).numpy()
    assert np.allclose(got, ref, rtol=1e-9, atol=1e-12), "torch GGX differs from the fitting code"

    models = [("MERL table", "nearest bin", MERL_CELLS * 3 * 4),
              ("GGX", "1 lobe", 32)]
    models += [("MLP", f"w{w}", None) for w in (16, 32, 64)]
    models += [("KRR", "n = 1024", (1024 * 7 + 5) * 4), ("KRR", "n = 10k", (10_000 * 7 + 5) * 4)]
    models += [("Nyström", "m = 668", (668 * 7 + 5) * 4), ("Nyström", "m = 4096", (4096 * 7 + 5) * 4)]

    rows = []
    for dname in devs:
        dev = torch.device(dname)
        threads = torch.get_num_threads() if dname == "cpu" else None
        hw = (torch.cuda.get_device_name(dev) if dname == "cuda"
              else f"{platform.processor() or 'CPU'} ({threads} threads)")
        table = torch.rand(3, MERL_CELLS, generator=g).to(dev)
        p_ggx = torch.tensor(p_np, dtype=torch.float32, device=dev)
        for B in args.batches:
            x = torch.rand(B, 4, generator=g).to(dev)
            ang = (torch.rand(B, 3, generator=g) * torch.tensor([np.pi / 2, np.pi / 2, np.pi])).to(dev)
            a = torch.randn(B, 3, generator=g); a[:, 2] = a[:, 2].abs(); a = (a / a.norm(dim=1, keepdim=True)).to(dev)
            b = torch.randn(B, 3, generator=g); b[:, 2] = b[:, 2].abs(); b = (b / b.norm(dim=1, keepdim=True)).to(dev)
            for method, variant, nbytes in models:
                if method == "MERL table":
                    fn = lambda: merl_lookup(table, ang)
                elif method == "GGX":
                    fn = lambda: ggx_torch(p_ggx, a, b)
                elif method == "MLP":
                    net = build_mlp(int(variant[1:]), 2).to(dev).eval()
                    nbytes = (sum(q.numel() for q in net.parameters()) + 6) * 4
                    fn = lambda net=net: net(x)
                else:
                    n = {"n = 1024": 1024, "n = 10k": 10_000, "m = 668": 668, "m = 4096": 4096}[variant]
                    C = torch.rand(n, 4, generator=g).to(dev)
                    coef = torch.randn(n, 3, generator=g).to(dev)
                    fn = lambda C=C, coef=coef: rbf_predict(x, C, coef, 0.2)
                t = time_fn(fn, dev)
                rows.append({"device": dname, "hardware": hw, "method": method, "variant": variant,
                             "storage_bytes": nbytes, "batch": B, "time_ms": 1e3 * t,
                             "queries_per_s": B / t, "ns_per_query": 1e9 * t / B})
                print(f"{dname:4s} B={B:>7,} {method:10s} {variant:12s} {1e3 * t:9.3f} ms  "
                      f"{B / t / 1e6:9.2f} M queries/s")

    df = pd.DataFrame(rows)
    tab = res / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    df.to_csv(tab / "inference_benchmark.csv", index=False)
    write_md(df, tab)


def md_table(d: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


def flops_per_query(method: str, variant: str) -> int:
    """Approximate floating-point operations per query (multiply-add = 2; exp, sqrt, pow = 1)."""
    if method == "MERL table":
        return 12                                    # index arithmetic, then 3 gathers
    if method == "GGX":
        return 60                                    # half vector, cosines, D, G, F, Lambert
    if method == "MLP":
        w = int(variant[1:])
        return 2 * (4 * w + w * w + 3 * w) + 2 * w   # 3 affine layers + 2 ReLU layers
    n = int(variant.split("= ")[1].replace("k", "000"))
    return n * (2 * 4 + 2 + 1 + 2 * 3)               # distance via matmul, scale, exp, 3 outputs


def write_md(df: pd.DataFrame, tab: Path):
    piv = df.pivot_table(index=["method", "variant", "storage_bytes"], columns=["device", "batch"],
                         values="queries_per_s", sort=False)
    piv = (piv / 1e6).round(2)
    piv.columns = [f"{d} B={b:,}" for d, b in piv.columns]
    piv.insert(0, "≈ FLOPs / query", [flops_per_query(m, v) for m, v, _ in piv.index])
    hw = "; ".join(sorted(set(f"{d}: {h}" for d, h in zip(df.device, df.hardware))))
    md = (f"Inference throughput, million queries per second (float32, median of repeated calls; "
          f"unfused PyTorch eager code for every model). {hw}.\n\n"
          + md_table(piv.reset_index()) + "\n")
    (tab / "inference_benchmark.md").write_bytes(md.encode("utf-8"))
    print(md)


if __name__ == "__main__":
    import sys
    if "--from-csv" in sys.argv:          # rebuild the markdown table without re-timing
        t = Path(load_common()["paths"]["results_dir"]) / "tables"
        write_md(pd.read_csv(t / "inference_benchmark.csv"), t)
    else:
        main()
