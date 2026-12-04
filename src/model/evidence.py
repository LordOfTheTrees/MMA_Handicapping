"""
Empirical-Bayes (evidence-maximisation) choice of L2 strengths, one per feature group.

Why this exists
---------------
Any L2 penalty is a Gaussian prior on the coefficients. Penalising raw coefficients with
one ``l2_lambda`` assumes a unit of every feature (1 ELO point, 1 cm, 1 day, 1.0 of a
style score) is equally plausible a priori; penalising standardised coefficients assumes
equal effect per standard deviation. Neither matches this feature set, and hand-picking a
strength per group would be arbitrary.

Instead, each group ``g`` gets its own prior precision ``alpha_g`` on its raw-space
coefficients, and ``alpha_g`` is *estimated from the training data* by maximising the
Laplace-approximated marginal likelihood (MacKay 1992, "The evidence framework"). The
fixed-point update is

    gamma_i  = 1 - A_i * [H^-1]_ii               (how well-determined parameter i is)
    alpha_g  = sum_{i in g} gamma_i  /  sum_{i in g} W_i^2

where ``H`` is the Hessian of the penalised objective at the MAP fit and ``A_i`` the
prior precision on parameter ``i``. A group the data pins down keeps a weak prior; a group
the data cannot distinguish from zero is shrunk. Nobody picks the numbers.

In this codebase the penalty term is ``lambda_j * W_kj^2``, i.e. ``alpha = 2 * lambda``.

Numerics are done in the preconditioned space ``Z = X / s`` (same as ``fit``), where the
Hessian is well conditioned; ``A_i * [H^-1]_ii`` is dimensionless, so the result is the
same as computing in raw space.

Softmax over six classes has one redundant direction per feature (adding a constant to
column ``j`` of every class row leaves probabilities unchanged). The data say nothing
about those directions, so they contribute ~0 to ``gamma`` and the prior pins them —
exactly the intended behaviour; no reference class is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .regression import N_CLASSES, MultinomialLogisticModel, _log_softmax, column_scales

#: Bounds on the per-parameter prior precision in the preconditioned space. The lower
#: bound keeps H invertible along softmax's redundant directions; the upper bound is
#: "pruned" — at 1e9 per scaled unit the group's coefficients are effectively zero.
_A_MIN = 1e-9
_A_MAX = 1e9


@dataclass
class EvidenceResult:
    """Outcome of :func:`fit_empirical_bayes`."""

    #: Per-feature L2 strengths (raw space, length ``n_features``) — pass to ``fit``.
    l2_per_feature: np.ndarray
    #: Per-group L2 strength (raw space).
    group_lambda: Dict[str, float]
    #: Per-group effective number of well-determined parameters (sum of gamma).
    group_gamma: Dict[str, float]
    #: Number of parameters in each group (= features in group x N_CLASSES).
    group_size: Dict[str, int]
    #: Fixed-point iterations run and whether the strengths stopped moving.
    n_iter: int
    converged: bool
    #: Laplace log-evidence at the final strengths (up to an additive constant).
    log_evidence: float
    #: The final MAP fit at ``l2_per_feature``.
    model: MultinomialLogisticModel
    history: List[Dict[str, float]] = field(default_factory=list)


def group_index(
    feature_names: Sequence[str], groups: Mapping[str, Sequence[str]]
) -> Dict[str, np.ndarray]:
    """Map group name -> column indices; every feature must be in exactly one group."""
    pos = {f: i for i, f in enumerate(feature_names)}
    out: Dict[str, np.ndarray] = {}
    seen: set = set()
    for g, feats in groups.items():
        idx = []
        for f in feats:
            if f not in pos:
                raise ValueError(f"penalty group {g!r} names unknown feature {f!r}")
            if f in seen:
                raise ValueError(f"feature {f!r} is in more than one penalty group")
            seen.add(f)
            idx.append(pos[f])
        out[g] = np.asarray(idx, dtype=int)
    missing = set(feature_names) - seen
    if missing:
        raise ValueError(f"features without a penalty group: {sorted(missing)}")
    return out


def data_hessian(W_raw: np.ndarray, Z: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Hessian of the summed multinomial NLL w.r.t. the preconditioned coefficients
    ``W_s = W_raw * scale`` (flattened row-major, index ``k * F + j``).

    H = sum_n (diag(p_n) - p_n p_n^T) (x) (z_n z_n^T), built block by block.
    """
    n_features = Z.shape[1]
    logits = Z @ (W_raw * scale).T
    P = np.exp(_log_softmax(logits))                       # (N, K)
    K, F = N_CLASSES, n_features
    H = np.zeros((K * F, K * F))
    for k in range(K):
        for l in range(k, K):
            w = P[:, k] * ((1.0 if k == l else 0.0) - P[:, l])  # D_n[k, l]
            block = (Z * w[:, None]).T @ Z
            H[k * F:(k + 1) * F, l * F:(l + 1) * F] = block
            if l != k:
                H[l * F:(l + 1) * F, k * F:(k + 1) * F] = block.T
    return H


def _clamp_group_lambda(lam: float, s_group: np.ndarray) -> float:
    """Keep 2*lam/s_j^2 inside [_A_MIN, _A_MAX] for every column of the group."""
    lo = float(np.max(_A_MIN * s_group ** 2 / 2.0))
    hi = float(np.min(_A_MAX * s_group ** 2 / 2.0))
    if lo > hi:
        return float(np.sqrt(lo * hi))
    return float(min(max(lam, lo), hi))


def fit_empirical_bayes(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    groups: Mapping[str, Sequence[str]],
    *,
    init_lambda: float = 1e-4,
    max_outer: int = 100,
    tol_log: float = 1e-3,
    lbfgs_max_iter: int = 10_000,
    ftol: float = 1e-12,
    gtol: float = 1e-7,
    verbose: bool = False,
) -> EvidenceResult:
    """
    Estimate one L2 strength per group by evidence maximisation, then return the MAP fit.

    Each outer step: MAP fit at the current strengths (warm-started, preconditioned),
    Hessian at the MAP, MacKay update of every group's precision. Stops when no group's
    strength moves by more than ``tol_log`` in natural-log terms.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    F = X.shape[1]
    gidx = group_index(feature_names, groups)
    scale = column_scales(X)
    Z = X / scale

    lam_g: Dict[str, float] = {
        g: _clamp_group_lambda(float(init_lambda), scale[idx]) for g, idx in gidx.items()
    }
    W_prev: Optional[np.ndarray] = None
    history: List[Dict[str, float]] = []
    converged = False
    model: Optional[MultinomialLogisticModel] = None
    gamma_g: Dict[str, float] = {}
    it = 0

    def _lam_vector() -> np.ndarray:
        v = np.empty(F)
        for g, idx in gidx.items():
            v[idx] = lam_g[g]
        return v

    for it in range(1, max_outer + 1):
        lam_vec = _lam_vector()
        model = MultinomialLogisticModel(n_features=F, l2_lambda=float(init_lambda))
        model.fit(
            X, y,
            max_iter=lbfgs_max_iter, ftol=ftol, gtol=gtol,
            precondition=True, l2_per_feature=lam_vec, init_W=W_prev,
        )
        W = np.asarray(model.W)
        W_prev = W

        # Prior precision per parameter in the preconditioned space, row-major (k, j).
        A = np.tile(2.0 * lam_vec / scale ** 2, N_CLASSES)
        H = data_hessian(W, Z, scale) + np.diag(A)
        try:
            Hinv_diag = np.diag(np.linalg.inv(H))
        except np.linalg.LinAlgError:
            Hinv_diag = np.diag(np.linalg.pinv(H))
        gamma = np.clip(1.0 - A * Hinv_diag, 0.0, 1.0).reshape(N_CLASSES, F)

        new_lam: Dict[str, float] = {}
        for g, idx in gidx.items():
            gam = float(gamma[:, idx].sum())
            wsq = float(np.sum(W[:, idx] ** 2))
            gamma_g[g] = gam
            alpha = gam / wsq if wsq > 0 else np.inf
            proposal = alpha / 2.0 if np.isfinite(alpha) else np.inf
            new_lam[g] = _clamp_group_lambda(proposal, scale[idx])

        delta = max(abs(np.log(new_lam[g]) - np.log(lam_g[g])) for g in gidx)
        history.append({**{f"lambda_{g}": lam_g[g] for g in gidx}, "max_dlog": float(delta)})
        if verbose:
            parts = "  ".join(f"{g}={lam_g[g]:.3g}(γ={gamma_g[g]:.2f})" for g in gidx)
            print(f"  [evidence] iter {it:>3}  max|Δlog λ|={delta:.2e}  {parts}", flush=True)
        lam_g = new_lam
        if delta < tol_log:
            converged = True
            break

    # Final MAP fit at the settled strengths.
    lam_vec = _lam_vector()
    model = MultinomialLogisticModel(n_features=F, l2_lambda=float(init_lambda))
    model.fit(
        X, y,
        max_iter=lbfgs_max_iter, ftol=ftol, gtol=gtol,
        precondition=True, l2_per_feature=lam_vec, init_W=W_prev,
    )
    W = np.asarray(model.W)
    A = np.tile(2.0 * lam_vec / scale ** 2, N_CLASSES)
    H = data_hessian(W, Z, scale) + np.diag(A)
    sign, logdet = np.linalg.slogdet(H)
    log_evidence = float(
        -model.final_loss - 0.5 * logdet + 0.5 * np.sum(np.log(A))
    ) if sign > 0 else float("nan")

    return EvidenceResult(
        l2_per_feature=lam_vec,
        group_lambda=dict(lam_g),
        group_gamma=dict(gamma_g),
        group_size={g: int(len(idx) * N_CLASSES) for g, idx in gidx.items()},
        n_iter=it,
        converged=converged,
        log_evidence=log_evidence,
        model=model,
        history=history,
    )


def format_evidence_report(res: EvidenceResult) -> str:
    """Human-readable summary for training logs."""
    lines = [
        f"  [evidence] empirical-Bayes penalty: {res.n_iter} iteration(s), "
        f"converged={res.converged}, log-evidence={res.log_evidence:.3f}",
        f"  [evidence]   {'group':<22s} {'lambda (raw)':>14s} {'gamma':>8s} {'of':>4s}",
    ]
    for g, lam in res.group_lambda.items():
        lines.append(
            f"  [evidence]   {g:<22s} {lam:>14.4g} {res.group_gamma.get(g, float('nan')):>8.2f} "
            f"{res.group_size[g]:>4d}"
        )
    return "\n".join(lines)


__all__: Tuple[str, ...] = (
    "EvidenceResult",
    "data_hessian",
    "fit_empirical_bayes",
    "format_evidence_report",
    "group_index",
)
