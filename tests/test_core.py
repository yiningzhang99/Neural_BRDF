"""Unit tests that need no MERL file: metrics, encoding, splits, geometry, GGX, KRR == GP mean."""
import numpy as np
import pytest

from brdf.common import features as F
from brdf.common import merl_io
from brdf.common.dataset import BRDFData
from brdf.common.metrics import gp_uncertainty, linear_rmse, log_rmse
from brdf.common.splits import make_split, train_indices


def random_data(n=300, eps=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    ang = np.c_[rng.uniform(0, np.pi / 2, n), rng.uniform(0, np.pi / 2 * 0.9, n), rng.uniform(0, np.pi, n)]
    f = np.exp(rng.normal(-1, 1, (n, 3)))
    return BRDFData(idx=np.arange(n), angles=ang, f=f, eps=eps)


# ---------------------------------------------------------------- metrics
def test_metrics_zero_when_perfect():
    d = random_data()
    assert log_rmse(d.y, d.y) == 0.0
    assert linear_rmse(d.y, d.f, d.eps) == pytest.approx(0.0, abs=1e-12)


def test_log_rmse_known_value():
    assert log_rmse(np.ones((4, 3)), np.zeros((4, 3))) == pytest.approx(1.0)


def test_gp_uncertainty_perfect_ranking():
    y = np.zeros((1000, 3))
    err = np.linspace(0.01, 1, 3000).reshape(1000, 3)
    m = gp_uncertainty(y + err, err, y)           # std == |error| exactly
    assert m["spearman_std_abserr"] == pytest.approx(1.0)
    assert m["coverage_2sigma"] == 1.0


# ---------------------------------------------------------------- encoding / splits
def test_log_roundtrip():
    f = np.array([[0.0, 0.5, 100.0]])
    assert np.allclose(F.from_log(F.to_log(f, 1e-3), 1e-3), f)


def test_features_range_and_periodicity():
    ang = np.array([[0.0, 0.0, 0.0], [np.pi / 2, np.pi / 2, np.pi - 1e-9]])
    x = F.encode(ang)
    assert np.allclose(x[0], [0, 0, 0, 1]) and np.allclose(x[1], [1, 1, 0, 1], atol=1e-6)


def test_splits_disjoint_and_nested():
    sp = make_split(np.arange(100000), 5000, 1000, 1, [0, 1])
    assert not (set(sp["test"]) & set(sp["val"])) and not (set(sp["pool"]) & set(sp["test"]))
    a, b = train_indices(sp, 128, 0), train_indices(sp, 1024, 0)
    assert np.array_equal(a, b[:128])
    assert not np.array_equal(train_indices(sp, 128, 1), a)


# ---------------------------------------------------------------- geometry
def test_half_diff_roundtrip():
    rng = np.random.default_rng(1)
    ang = np.c_[rng.uniform(0, 1.4, 500), rng.uniform(0, 1.4, 500), rng.uniform(0, np.pi, 500)]
    wi, wo = merl_io.half_diff_to_in_out(ang)
    assert np.allclose(np.linalg.norm(wi, axis=1), 1) and np.allclose(np.linalg.norm(wo, axis=1), 1)
    back = merl_io.in_out_to_half_diff(wi, wo)
    assert np.allclose(back, ang, atol=1e-9)


def test_index_angle_roundtrip():
    idx = np.arange(merl_io.N_TOTAL)[::997]
    ang = merl_io.grid_angles()[idx]
    assert np.array_equal(merl_io.angles_to_index(ang[:, 0], ang[:, 1], ang[:, 2]), idx)


# ---------------------------------------------------------------- models
def test_ggx_recovers_own_parameters():
    from brdf.analytic.fit import GGXModel
    from brdf.analytic.ggx import cosines, ggx_eval

    d = random_data(2000)
    true = np.array([0.1, 0.2, 0.3, 0.5, 0.5, 0.4, 0.15, 0.3])
    wi, wo = d.directions
    keep = (wi[:, 2] > 0.05) & (wo[:, 2] > 0.05)
    d = BRDFData(idx=d.idx[keep], angles=d.angles[keep],
                 f=ggx_eval(true, *cosines(wi[keep], wo[keep])), eps=1e-3)
    m = GGXModel(n_random_inits=4, max_nfev=500)
    m.fit(d)
    assert log_rmse(m.predict(d), d.y) < 1e-3


def test_ggx2_fits_two_lobe_data_and_beats_one_lobe():
    from brdf.analytic.fit import GGX2Model, GGXModel
    from brdf.analytic.ggx import cosines, ggx_eval

    d = random_data(2000, seed=7)
    true = np.array([0.05, 0.05, 0.05, 2.0, 1.5, 1.0, 0.05, 0.6, 0.3, 0.3, 0.3, 0.4, 0.05])
    wi, wo = d.directions
    keep = (wi[:, 2] > 0.05) & (wo[:, 2] > 0.05)
    d = BRDFData(idx=d.idx[keep], angles=d.angles[keep],
                 f=ggx_eval(true, *cosines(wi[keep], wo[keep])), eps=1e-3)
    one = GGXModel(n_random_inits=2, max_nfev=300); i1 = one.fit(d)
    two = GGX2Model(n_random_inits=2, max_nfev=300); i2 = two.fit(d)
    assert i2["train_log_rmse"] <= i1["train_log_rmse"] + 1e-9      # nested via warm starts
    assert i2["train_log_rmse"] < 0.5 * i1["train_log_rmse"]
    assert two.storage_bytes() == 13 * 4 and one.storage_bytes() == 8 * 4


def test_gp_mean_equals_krr():
    from brdf.learned.kernel.gp import GPModel
    from brdf.learned.kernel.krr import KRRModel

    tr, te = random_data(400, seed=2), random_data(200, seed=3)
    k = KRRModel(lengthscale=0.3, lam=1e-3, device="cpu"); k.fit(tr)
    g = GPModel(lengthscale=0.3, lam=1e-3, device="cpu"); g.fit(tr)
    mean, std = g.predict_with_std(te)
    assert np.allclose(k.predict(te), mean, atol=1e-8)
    assert np.allclose(g.predict(te), mean, atol=1e-8)
    assert (std > 0).all()


def test_krr_matches_dense_solve():
    """In-place Cholesky path == plain numpy solve of (K + lam I) alpha = y - mean."""
    from brdf.learned.kernel.krr import KRRModel

    tr, te = random_data(300, seed=4), random_data(50, seed=5)
    m = KRRModel(lengthscale=0.25, lam=1e-2, device="cpu"); m.fit(tr)
    X, Xs = tr.features.astype(np.float64), te.features.astype(np.float64)
    k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * 0.25**2))
    alpha = np.linalg.solve(k(X, X) + 1e-2 * np.eye(len(X)), tr.y - tr.y.mean(0))
    assert np.allclose(m.predict(te), k(Xs, X) @ alpha + tr.y.mean(0), atol=1e-7)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_krr_peak_memory_is_one_gram(monkeypatch):
    """KRR at 100k only fits an 80 GB GPU if the fit never holds a second n x n copy.
    Small row blocks make the Gram temporaries negligible here, as they are at n = 100k."""
    import torch
    import brdf.learned.kernel.krr as krr
    from brdf.learned.kernel.krr import KRRModel
    from brdf.learned.kernel.rbf import rbf_gram_plus_diag

    monkeypatch.setattr(krr, "rbf_gram_plus_diag", lambda x, ls, d: rbf_gram_plus_diag(x, ls, d, block=128))
    tr = random_data(4000, seed=6)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    KRRModel(lengthscale=0.25, lam=1e-3, device="cuda").fit(tr)
    torch.cuda.synchronize()
    gram = 4000**2 * 8
    assert torch.cuda.max_memory_allocated() - base < 1.3 * gram


def test_mlp_fits_small_problem():
    from brdf.learned.neural.mlp import MLPModel

    d = random_data(256)
    m = MLPModel(width=32, max_steps=300, eval_every_steps=50, patience_steps=10**9, device="cpu")
    m.fit(d, d)
    assert log_rmse(m.predict(d), d.y) < np.std(d.y)       # better than predicting the mean
    assert m.storage_bytes() == (4 * 32 + 32 + 32 * 32 + 32 + 32 * 3 + 3 + 6) * 4


def test_gp_evidence_optimization_improves_on_start():
    from brdf.learned.kernel.gp import GPModel

    tr = random_data(200, seed=6)
    start = GPModel(lengthscale=0.8, lam=1e-2, device="cpu"); start.fit(tr)
    opt, res = GPModel.fit_by_evidence(tr, 0.8, 1e-2, device="cpu")
    assert opt.log_marginal_likelihood() >= start.log_marginal_likelihood() - 1e-6


def test_mlp_checkpoint_resume(tmp_path):
    """A finished run leaves a checkpoint; rerunning resumes from it instead of retraining."""
    from brdf.learned.neural.mlp import MLPModel

    d = random_data(512)
    ck = tmp_path / "run.pt"
    kw = dict(width=16, batch_size=128, max_steps=400, eval_every_steps=40, patience_steps=10**9,
              device="cpu", ckpt_path=str(ck), ckpt_every_s=0.0)
    m1 = MLPModel(**kw); info1 = m1.fit(d, d)
    assert ck.exists() and info1["steps"] == 400
    m2 = MLPModel(**kw); info2 = m2.fit(d, d)            # resumes at the end: no extra training
    assert info2["steps"] == 400
    assert np.allclose(m1.predict(d), m2.predict(d), atol=1e-6)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_mlp_checkpoint_resume_cuda(tmp_path):
    """Resume on GPU from a checkpoint written mid-run (the case that crashed on Colab)."""
    from brdf.learned.neural.mlp import MLPModel

    d = random_data(512)
    ck = tmp_path / "run.pt"
    kw = dict(width=16, batch_size=128, eval_every_steps=40, patience_steps=10**9,
              device="cuda", ckpt_path=str(ck), ckpt_every_s=0.0)
    MLPModel(max_steps=200, **kw).fit(d, d)                  # leaves a checkpoint at step 200
    info = MLPModel(max_steps=400, **kw).fit(d, d)           # longer run resumes from it
    assert info["steps"] == 400


# ---------------------------------------------------------------- Nystrom KRR, GGX + residual
def test_nystrom_with_all_points_as_centres_equals_krr():
    """m = n and C = X: argmin ||y - K b||^2 + lam b^T K b is KRR's (K + lam I)^{-1} y."""
    from brdf.learned.kernel.krr import KRRModel
    from brdf.learned.kernel.nystrom import NystromKRRModel

    tr, va, te = random_data(300, seed=4), random_data(60, seed=6), random_data(50, seed=5)
    ny = NystromKRRModel(n_centers=300, lengthscales=[0.25], lams=[1e-2], device="cpu")
    info = ny.fit(tr, va)
    krr = KRRModel(lengthscale=0.25, lam=1e-2, device="cpu"); krr.fit(tr)
    assert info["rank"] == 300                                              # nothing truncated
    assert np.allclose(ny.predict(te), krr.predict(te), atol=1e-5)
    assert ny.storage_bytes() == krr.storage_bytes()


def test_nystrom_selection_on_subset_then_full_refit(tmp_path):
    from brdf.learned.kernel.nystrom import NystromKRRModel

    tr, va = random_data(2000, seed=8), random_data(200, seed=9)
    ny = NystromKRRModel(n_centers=64, lengthscales=[0.1, 0.4], lams=[1e-4, 1e-2], select_n=500,
                         device="cpu", ckpt_path=str(tmp_path / "ny.pt"))
    info = ny.fit(tr, va)
    stages = [row[3] for row in info["val_table"]]
    assert stages.count("subset") == 4 and stages.count("full") == 2       # 2 ls x 2 lam, then 2 lam
    assert ny.storage_bytes() == (64 * 7 + 5) * 4
    back = NystromKRRModel.load(tmp_path / "ny.pt", device="cpu")
    assert np.allclose(back.predict(va), ny.predict(va))


def test_ggx_residual_hybrid_reuses_the_ggx_baseline():
    """The GGX part of GGX + KRR is the plain GGX fit (same seed / settings); prediction = sum."""
    from brdf.analytic.fit import GGXModel
    from brdf.analytic.ggx import cosines, ggx_eval
    from brdf.learned.hybrid import GGXKRRModel

    d = random_data(600, seed=11)
    wi, wo = d.directions
    keep = (wi[:, 2] > 0.05) & (wo[:, 2] > 0.05)
    true = np.array([0.1, 0.08, 0.06, 1.0, 0.8, 0.6, 0.15, 0.4])
    f = ggx_eval(true, *cosines(wi[keep], wo[keep])) * (1 + 0.3 * np.sin(4 * d.angles[keep, 1:2]))
    d = BRDFData(idx=d.idx[keep], angles=d.angles[keep], f=f, eps=1e-3)
    tr, te = BRDFData(d.idx[:300], d.angles[:300], d.f[:300], 1e-3), BRDFData(d.idx[300:], d.angles[300:], d.f[300:], 1e-3)
    ggx_hp = dict(n_random_inits=2, max_nfev=300)
    g = GGXModel(seed=0, **ggx_hp); g.fit(tr)
    h = GGXKRRModel(ggx=ggx_hp, seed=0, lengthscale=0.3, lam=1e-3, device="cpu"); h.fit(tr)
    assert np.allclose(h.base.params, g.params)
    assert np.allclose(h.predict(te), g.predict(te) + h.learner.predict(te))
    assert h.storage_bytes() == 32 + h.learner.storage_bytes()
    assert log_rmse(h.predict(te), te.y) < log_rmse(g.predict(te), te.y)   # residual is learnable
