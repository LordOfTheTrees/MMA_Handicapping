"""Empirical-Bayes penalty strengths: the data, not a person, decides how hard to shrink."""
from __future__ import annotations

import numpy as np
import pytest

from src.matchup.interactions import FEATURE_NAMES, PENALTY_GROUPS
from src.model.evidence import data_hessian, fit_empirical_bayes, group_index
from src.model.regression import N_CLASSES, _nll_and_grad, column_scales


def _problem(n: int = 2500, seed: int = 0):
    """Two signal features (different units) and a group of three pure-noise features."""
    rng = np.random.default_rng(seed)
    scales = np.array([300.0, 0.3, 0.3, 0.3, 50.0])
    Z = rng.normal(size=(n, scales.size))
    W_true = np.zeros((N_CLASSES, scales.size))
    W_true[:, 0] = rng.normal(scale=0.8, size=N_CLASSES)     # strong, own group
    W_true[:, 4] = rng.normal(scale=0.4, size=N_CLASSES)     # moderate, own group
    P = np.exp(Z @ W_true.T)
    P /= P.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(N_CLASSES, p=row) for row in P])
    names = ["sig_a", "noise_1", "noise_2", "noise_3", "sig_b"]
    groups = {"a": ("sig_a",), "noise": ("noise_1", "noise_2", "noise_3"), "b": ("sig_b",)}
    return Z * scales, y, names, groups


def test_data_hessian_matches_finite_differences_of_the_gradient() -> None:
    X, y, _, _ = _problem(n=400)
    s = column_scales(X)
    Z = X / s
    rng = np.random.default_rng(1)
    W_s = rng.normal(scale=0.2, size=(N_CLASSES, X.shape[1]))
    H = data_hessian(W_s / s, Z, s)
    eps = 1e-5
    theta = W_s.ravel()
    num = np.empty_like(H)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = eps
        gp = _nll_and_grad(theta + e, Z, y, 0.0)[1]
        gm = _nll_and_grad(theta - e, Z, y, 0.0)[1]
        num[:, i] = (gp - gm) / (2 * eps)
    np.testing.assert_allclose(H, num, rtol=1e-4, atol=1e-4)


def test_noise_group_is_shrunk_and_signal_groups_are_not() -> None:
    X, y, names, groups = _problem()
    res = fit_empirical_bayes(X, y, names, groups, init_lambda=1e-3)
    assert res.converged
    assert res.model.converged
    s = column_scales(X)
    # Compare prior precision per *standard deviation* so units do not decide the answer.
    prec_sd = {g: 2 * res.group_lambda[g] / s[names.index(feats[0])] ** 2
               for g, feats in groups.items()}
    assert prec_sd["noise"] > 100 * prec_sd["a"]
    assert prec_sd["noise"] > 100 * prec_sd["b"]
    # The signal groups are well determined: most of their non-redundant parameters count.
    assert res.group_gamma["a"] > 0.6 * (N_CLASSES - 1)
    assert res.group_gamma["noise"] < 0.3 * 3 * (N_CLASSES - 1)
    W = res.model.W
    assert np.linalg.norm(W[:, 1:4]) * 0.3 < 0.05 * np.linalg.norm(W[:, 0]) * 300.0


def test_per_feature_vector_follows_groups() -> None:
    X, y, names, groups = _problem(n=600)
    res = fit_empirical_bayes(X, y, names, groups)
    lam = res.l2_per_feature
    assert lam[1] == lam[2] == lam[3] == res.group_lambda["noise"]
    assert lam[0] == res.group_lambda["a"]
    assert np.isfinite(res.log_evidence)


def test_group_index_rejects_bad_groupings() -> None:
    with pytest.raises(ValueError, match="unknown feature"):
        group_index(["a", "b"], {"g": ("a", "c")})
    with pytest.raises(ValueError, match="more than one"):
        group_index(["a", "b"], {"g": ("a", "b"), "h": ("a",)})
    with pytest.raises(ValueError, match="without a penalty group"):
        group_index(["a", "b"], {"g": ("a",)})


def test_production_penalty_groups_cover_every_feature_once() -> None:
    idx = group_index(FEATURE_NAMES, PENALTY_GROUPS)
    assert sorted(np.concatenate(list(idx.values())).tolist()) == list(range(len(FEATURE_NAMES)))
