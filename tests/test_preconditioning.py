"""The optimiser fix must change the path to the minimum, never the minimum itself.

``fit(precondition=True)`` (the default) optimises over ``X / column_std`` but applies the
L2 penalty to the *raw-space* coefficients, so the objective is exactly the one the raw
path minimises. These tests pin that contract:

* the vectorised loss equals the historical per-sample loop (whose "Huber" branch was a
  no-op), and its gradient is correct;
* with the penalty ON, preconditioned and raw fits reach the same coefficients;
* on a badly conditioned problem shaped like the real feature matrix, the raw path stalls
  at its iteration cap while the preconditioned path converges to a lower loss.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.model.regression import (
    N_CLASSES,
    MultinomialLogisticModel,
    _log_softmax,
    _nll_and_grad,
    _robust_nll_and_grad,
    column_scales,
)


def _reference_loop_loss(params, X, y, delta, l2_lambda):
    """Verbatim semantics of the pre-vectorisation implementation (both branches equal)."""
    n, f = X.shape
    W = params.reshape(N_CLASSES, f)
    log_p = _log_softmax(X @ W.T)
    p = np.exp(log_p)
    total = 0.0
    g_logits = np.zeros_like(log_p)
    for i in range(n):
        neg_lp = -log_p[i, y[i]]
        total += neg_lp if neg_lp <= delta else delta + (neg_lp - delta)
        g = p[i].copy()
        g[y[i]] -= 1.0
        g_logits[i] = g
    total += l2_lambda * np.sum(W ** 2)
    return total, (g_logits.T @ X + 2.0 * l2_lambda * W).ravel()


def _informative_wide_scale_problem(n: int = 3000, seed: int = 0):
    """Labels drawn from a true softmax model; columns span ~4 orders of magnitude."""
    rng = np.random.default_rng(seed)
    scales = np.array([570.0, 3000.0, 0.3, 0.3, 5.0, 0.5, 0.1, 40.0])
    Z = rng.normal(size=(n, scales.size))
    W_true = rng.normal(scale=0.4, size=(N_CLASSES, scales.size))
    P = np.exp(Z @ W_true.T)
    P /= P.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(N_CLASSES, p=row) for row in P])
    return Z * scales, y


def _small_problem(seed: int = 1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 5)) * np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    W_true = rng.normal(scale=0.5, size=(N_CLASSES, 5))
    P = np.exp(X @ W_true.T)
    P /= P.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(N_CLASSES, p=row) for row in P])
    return X, y


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delta", [0.1, 1.27, 50.0])
def test_vectorised_loss_matches_historical_loop(delta: float) -> None:
    X, y = _small_problem()
    params = np.random.default_rng(2).normal(scale=0.3, size=N_CLASSES * X.shape[1])
    ref_l, ref_g = _reference_loop_loss(params, X, y, delta, 3e-3)
    new_l, new_g = _robust_nll_and_grad(params, X, y, delta, 3e-3)
    assert new_l == pytest.approx(ref_l, rel=1e-12)
    np.testing.assert_allclose(new_g, ref_g, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("use_scale", [False, True])
def test_gradient_matches_finite_differences(use_scale: bool) -> None:
    X, y = _small_problem()
    rng = np.random.default_rng(3)
    params = rng.normal(scale=0.3, size=N_CLASSES * X.shape[1])
    lam = rng.uniform(0.01, 0.5, size=X.shape[1])
    s = column_scales(X) if use_scale else None
    _, g = _nll_and_grad(params, X, y, lam, s)
    eps = 1e-6
    num = np.empty_like(params)
    for i in range(params.size):
        e = np.zeros_like(params)
        e[i] = eps
        num[i] = (
            _nll_and_grad(params + e, X, y, lam, s)[0] - _nll_and_grad(params - e, X, y, lam, s)[0]
        ) / (2 * eps)
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-5)


def test_scaled_penalty_is_the_raw_penalty() -> None:
    """Loss at W_s with penalty_scale=s on X/s == loss at W_raw=W_s/s on raw X."""
    X, y = _small_problem()
    s = column_scales(X)
    W_s = np.random.default_rng(4).normal(size=(N_CLASSES, X.shape[1]))
    l_scaled, _ = _nll_and_grad(W_s.ravel(), X / s, y, 0.2, s)
    l_raw, _ = _nll_and_grad((W_s / s).ravel(), X, y, 0.2)
    assert l_scaled == pytest.approx(l_raw, rel=1e-12)


# ---------------------------------------------------------------------------
# Same objective => same model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lam", [0.0, 1e-3, 1.0, 25.0])
def test_preconditioned_and_raw_reach_the_same_coefficients(lam: float) -> None:
    X, y = _small_problem()
    kw = dict(max_iter=50_000, ftol=1e-15, gtol=1e-10)
    raw = MultinomialLogisticModel(X.shape[1], l2_lambda=lam).fit(X, y, precondition=False, **kw)
    pre = MultinomialLogisticModel(X.shape[1], l2_lambda=lam).fit(X, y, **kw)
    assert raw.converged and pre.converged
    assert pre.final_loss == pytest.approx(raw.final_loss, rel=1e-9)
    if lam > 0:  # with lam=0 W is identified only up to a per-feature shift across classes
        np.testing.assert_allclose(pre.W, raw.W, rtol=1e-4, atol=1e-5)
    for x in X[:30]:
        np.testing.assert_allclose(pre.predict_proba(x), raw.predict_proba(x), atol=1e-6)


def test_final_loss_is_reported_in_raw_space() -> None:
    X, y = _informative_wide_scale_problem(n=800)
    m = MultinomialLogisticModel(X.shape[1], l2_lambda=1e-3).fit(X, y)
    raw_obj, _ = _nll_and_grad(m.W.ravel(), X, y, 1e-3)
    assert m.final_loss == pytest.approx(raw_obj, rel=1e-10)


def test_preconditioning_fixes_the_stall_on_wide_scale_input() -> None:
    """The production failure in miniature: raw stalls at the cap, preconditioned converges."""
    X, y = _informative_wide_scale_problem()
    lam = 1.28e-4
    raw = MultinomialLogisticModel(X.shape[1], l2_lambda=lam).fit(
        X, y, precondition=False, max_iter=2000
    )
    pre = MultinomialLogisticModel(X.shape[1], l2_lambda=lam).fit(X, y, max_iter=2000, strict=True)
    assert pre.converged is True
    assert pre.n_iter < 200
    assert raw.converged is False
    assert pre.final_loss < raw.final_loss


# ---------------------------------------------------------------------------
# Per-feature penalties and warm starts (used by the empirical-Bayes fit)
# ---------------------------------------------------------------------------

def test_uniform_per_feature_penalty_equals_scalar() -> None:
    X, y = _small_problem()
    a = MultinomialLogisticModel(X.shape[1], l2_lambda=0.3).fit(X, y)
    b = MultinomialLogisticModel(X.shape[1], l2_lambda=99.0).fit(
        X, y, l2_per_feature=np.full(X.shape[1], 0.3)
    )
    np.testing.assert_allclose(a.W, b.W, rtol=1e-6, atol=1e-8)


def test_heavier_penalty_on_one_feature_shrinks_only_that_feature_most() -> None:
    X, y = _small_problem()
    lam = np.full(X.shape[1], 1e-3)
    lam[2] = 1e3
    m = MultinomialLogisticModel(X.shape[1]).fit(X, y, l2_per_feature=lam)
    norms = np.linalg.norm(m.W, axis=0)
    assert norms[2] < 0.05 * np.min(np.delete(norms, 2))


def test_warm_start_at_optimum_converges_immediately() -> None:
    X, y = _informative_wide_scale_problem(n=800)
    first = MultinomialLogisticModel(X.shape[1], l2_lambda=1e-2).fit(X, y)
    again = MultinomialLogisticModel(X.shape[1], l2_lambda=1e-2).fit(X, y, init_W=first.W)
    assert again.converged
    assert again.n_iter <= 3
    np.testing.assert_allclose(again.W, first.W, rtol=1e-4, atol=1e-6)


def test_old_pickle_without_precondition_fields_loads() -> None:
    X, y = _small_problem()
    m = MultinomialLogisticModel(X.shape[1]).fit(X, y)
    state = dict(m.__dict__)
    state.pop("preconditioned")
    state.pop("l2_per_feature")
    restored = MultinomialLogisticModel.__new__(MultinomialLogisticModel)
    restored.__setstate__(state)
    assert restored.preconditioned is False
    assert restored.l2_per_feature is None


def test_converges_from_zero_when_some_features_are_penalised_off() -> None:
    """
    Empirical Bayes can put an enormous strength on a group it switches off. Scaling by SD
    alone then leaves that direction penalty-dominated and L-BFGS stalls from a cold start
    (seen on bootstrap refits). The preconditioner folds the penalty into the scale.
    """
    X, y = _informative_wide_scale_problem()
    lam = np.full(X.shape[1], 1e-4)
    lam[1] = 5e10        # the 3000-scale "age-like" column switched off
    lam[6] = 1e8         # a small-scale column switched off
    m = MultinomialLogisticModel(X.shape[1]).fit(X, y, l2_per_feature=lam, max_iter=2000, strict=True)
    assert m.converged is True
    assert m.n_iter < 300
    raw = MultinomialLogisticModel(X.shape[1]).fit(
        X, y, l2_per_feature=lam, max_iter=50_000, ftol=1e-15, gtol=1e-10, precondition=False
    )
    assert m.final_loss <= raw.final_loss + 1e-6 * abs(raw.final_loss)
