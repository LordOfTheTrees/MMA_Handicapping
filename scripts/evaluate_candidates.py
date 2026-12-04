#!/usr/bin/env python3
"""
Walk-forward comparison of regression candidates on the real data (Phase 3 of the
2026-12 optimizer/penalty plan). Built to run in GitHub Actions — see
``.github/workflows/model-evaluation.yml`` — so nobody needs a local machine.

For each evaluation year ``Y``: train on every Tier-1 decisive fight dated before Jan 1
``Y`` and score every Tier-1 decisive fight in calendar ``Y`` (fighter-A perspective,
point-in-time ELO and style axes — the same protocol as ``src.eval.tuning_harness``).
Data and ELO are built once; each year only rebuilds its feature matrices, and every
candidate is scored on the *same* rows, so differences are paired per fight.

Candidates
----------
shipped_raw         What production has shipped so far: raw-space L-BFGS from zero,
                    stopped at ``lbfgs_max_iter`` (it never converged).
converged_uniform   Same objective (current ``l2_lambda`` on raw coefficients), solved to
                    convergence with the preconditioner. The penalty is effectively
                    negligible here, so this is ~maximum likelihood.
empirical_bayes     One L2 strength per ``PENALTY_GROUPS`` group, estimated from each
                    fold's training data by evidence maximisation. No hand-set strengths.

Decision rule (documented in docs/hyperparameter-tuning.md): adopt ``empirical_bayes``
only if it beats ``converged_uniform`` by more than two paired standard errors of the
per-fight log-loss difference; otherwise ship ``converged_uniform``.

Usage:
    python scripts/evaluate_candidates.py --data-dir ./data --years 2015-2026 \\
        --out eval_results.json --summary-md eval_summary.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.eval.fight_scoring import filter_tier1_fights_in_calendar_year  # noqa: E402
from src.matchup.interactions import FEATURE_NAMES, PENALTY_GROUPS  # noqa: E402
from src.model.evidence import fit_empirical_bayes  # noqa: E402
from src.model.regression import MultinomialLogisticModel  # noqa: E402
from src.pipeline import MMAPredictor  # noqa: E402

_WIN = (0, 1, 2)
_EPS = 1e-15

FitResult = Tuple[MultinomialLogisticModel, Dict[str, Any]]


def _fit_shipped_raw(X: np.ndarray, y: np.ndarray, cfg: Config) -> FitResult:
    m = cfg.model
    model = MultinomialLogisticModel(X.shape[1], delta=m.huber_delta, l2_lambda=m.l2_lambda)
    model.fit(X, y, max_iter=m.lbfgs_max_iter, ftol=m.lbfgs_ftol, gtol=m.lbfgs_gtol,
              precondition=False)
    return model, {}


def _fit_converged_uniform(X: np.ndarray, y: np.ndarray, cfg: Config) -> FitResult:
    m = cfg.model
    model = MultinomialLogisticModel(X.shape[1], delta=m.huber_delta, l2_lambda=m.l2_lambda)
    model.fit(X, y, max_iter=m.lbfgs_max_iter, ftol=m.lbfgs_ftol, gtol=m.lbfgs_gtol,
              precondition=True)
    return model, {}


def _fit_empirical_bayes(X: np.ndarray, y: np.ndarray, cfg: Config) -> FitResult:
    m = cfg.model
    ev = fit_empirical_bayes(
        X, y, list(FEATURE_NAMES), PENALTY_GROUPS,
        init_lambda=m.l2_lambda, lbfgs_max_iter=m.lbfgs_max_iter,
        ftol=m.lbfgs_ftol, gtol=m.lbfgs_gtol,
    )
    extra = {
        "group_lambda": {g: float(v) for g, v in ev.group_lambda.items()},
        "group_gamma": {g: float(v) for g, v in ev.group_gamma.items()},
        "evidence_iterations": int(ev.n_iter),
        "evidence_converged": bool(ev.converged),
        "log_evidence": float(ev.log_evidence),
    }
    return ev.model, extra


CANDIDATES: Dict[str, Callable[[np.ndarray, np.ndarray, Config], FitResult]] = {
    "shipped_raw": _fit_shipped_raw,
    "converged_uniform": _fit_converged_uniform,
    "empirical_bayes": _fit_empirical_bayes,
}
BASELINE = "converged_uniform"


def _parse_years(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def _per_fight_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    p = np.clip(probs, _EPS, 1.0)
    ll = -np.log(p[np.arange(len(y)), y])
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    brier = np.sum((oh - probs) ** 2, axis=1)
    p_win = np.clip(probs[:, list(_WIN)].sum(axis=1), _EPS, 1 - _EPS)
    is_win = np.isin(y, _WIN)
    wl_ll = np.where(is_win, -np.log(p_win), -np.log(1 - p_win))
    acc = (np.argmax(probs, axis=1) == y).astype(float)
    wl_acc = ((p_win >= 0.5) == is_win).astype(float)
    return {"log_loss": ll, "brier": brier, "wl_log_loss": wl_ll, "accuracy": acc,
            "wl_accuracy": wl_acc}


def _per_sd_effects(model: MultinomialLogisticModel, X: np.ndarray) -> Dict[str, float]:
    """Column norm of W times feature SD: logit movement per 1-SD change, comparable across units."""
    sd = np.std(X, axis=0)
    norms = np.linalg.norm(model.W, axis=0) * sd
    return {f: float(v) for f, v in zip(FEATURE_NAMES, norms)}


def run(data_dir: Path, years: Sequence[int], candidates: Sequence[str]) -> Dict[str, Any]:
    cfg = Config()
    pred = MMAPredictor(cfg)
    print(f"[eval] load_data {data_dir}", flush=True)
    pred.load_data(data_dir)
    print("[eval] build_elo ...", flush=True)
    pred.build_elo()

    per_fight: Dict[str, Dict[str, List[np.ndarray]]] = {
        c: {k: [] for k in ("log_loss", "brier", "wl_log_loss", "accuracy", "wl_accuracy")}
        for c in candidates
    }
    years_out: List[Dict[str, Any]] = []

    for yr in years:
        pred.config.holdout_start_date = date(yr, 1, 1)
        pred.train_regression(fit_model=False)
        X_tr, y_tr = pred._X_train, pred._y_train
        eval_fights = filter_tier1_fights_in_calendar_year(
            pred.fights, pred.config.master_start_year, yr
        )
        try:
            X_ev, y_ev, _, _ = pred.build_xyw_for_fights(eval_fights)
        except RuntimeError:
            print(f"[eval] {yr}: no decisive Tier-1 fights; skipped", flush=True)
            continue
        row: Dict[str, Any] = {"year": yr, "n_train": int(len(y_tr)), "n_eval": int(len(y_ev)),
                               "candidates": {}}
        for c in candidates:
            t0 = time.perf_counter()
            model, extra = CANDIDATES[c](X_tr, y_tr, pred.config)
            secs = time.perf_counter() - t0
            met = _per_fight_metrics(model.predict_proba(X_ev), y_ev)
            for k, v in met.items():
                per_fight[c][k].append(v)
            row["candidates"][c] = {
                **{k: float(np.mean(v)) for k, v in met.items()},
                "converged": bool(model.converged),
                "n_iter": int(model.n_iter or 0),
                "fit_seconds": round(secs, 3),
                "train_objective": float(model.final_loss),
                "per_sd_effect": _per_sd_effects(model, X_tr),
                **extra,
            }
            print(
                f"[eval] {yr}  {c:<18s} log-loss {row['candidates'][c]['log_loss']:.4f}  "
                f"converged={model.converged} n_iter={model.n_iter} ({secs:.1f}s)",
                flush=True,
            )
        years_out.append(row)

    summary: Dict[str, Any] = {}
    base_ll = np.concatenate(per_fight[BASELINE]["log_loss"]) if BASELINE in candidates else None
    for c in candidates:
        cat = {k: np.concatenate(v) for k, v in per_fight[c].items()}
        s: Dict[str, Any] = {k: float(np.mean(v)) for k, v in cat.items()}
        s["n_fights"] = int(len(cat["log_loss"]))
        if base_ll is not None and c != BASELINE:
            d = cat["log_loss"] - base_ll
            s["log_loss_minus_baseline"] = float(np.mean(d))
            s["paired_se"] = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        summary[c] = s

    decision = None
    if "empirical_bayes" in summary and BASELINE in summary:
        eb = summary["empirical_bayes"]
        better = eb["log_loss_minus_baseline"] < -2.0 * eb["paired_se"]
        decision = {
            "adopt": "empirical_bayes" if better else BASELINE,
            "rule": "empirical_bayes must beat converged_uniform by > 2 paired SE of per-fight log-loss",
        }
    return {"years": years_out, "summary": summary, "baseline": BASELINE, "decision": decision}


def to_markdown(res: Dict[str, Any]) -> str:
    lines = ["# Regression candidate walk-forward evaluation", ""]
    cands = list(res["summary"].keys())
    lines += ["## Pooled over all evaluation fights", "",
              "| candidate | fights | log-loss | Δ vs " + res["baseline"] + " (± paired SE) | W/L log-loss | accuracy | Brier |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in cands:
        s = res["summary"][c]
        delta = (f"{s['log_loss_minus_baseline']:+.4f} ± {s['paired_se']:.4f}"
                 if "log_loss_minus_baseline" in s else "—")
        lines.append(f"| {c} | {s['n_fights']} | {s['log_loss']:.4f} | {delta} | "
                     f"{s['wl_log_loss']:.4f} | {s['accuracy']:.3f} | {s['brier']:.4f} |")
    if res.get("decision"):
        lines += ["", f"**Decision:** adopt `{res['decision']['adopt']}` ({res['decision']['rule']})."]

    lines += ["", "## Per year (log-loss; converged / iterations)", "",
              "| year | n eval | " + " | ".join(cands) + " |",
              "|---|---:|" + "---:|" * len(cands)]
    for row in res["years"]:
        cells = []
        for c in cands:
            r = row["candidates"][c]
            cells.append(f"{r['log_loss']:.4f} ({'✓' if r['converged'] else '✗'} {r['n_iter']})")
        lines.append(f"| {row['year']} | {row['n_eval']} | " + " | ".join(cells) + " |")

    if res["years"]:
        last = res["years"][-1]
        lines += ["", f"## Effect per 1 SD of each feature (‖W column‖ × SD), fit for {last['year']}", "",
                  "| feature | " + " | ".join(cands) + " |", "|---|" + "---:|" * len(cands)]
        for f in FEATURE_NAMES:
            lines.append(f"| {f} | " + " | ".join(
                f"{last['candidates'][c]['per_sd_effect'][f]:.4f}" for c in cands) + " |")
        eb = last["candidates"].get("empirical_bayes")
        if eb and "group_lambda" in eb:
            lines += ["", f"## Empirical-Bayes group strengths, fit for {last['year']}", "",
                      "| group | λ (raw units) | γ (well-determined params) |", "|---|---:|---:|"]
            for g, lam in eb["group_lambda"].items():
                lines.append(f"| {g} | {lam:.4g} | {eb['group_gamma'][g]:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--years", default="2015-2026", help="e.g. 2015-2026 or 2019,2021,2023-2025")
    ap.add_argument("--candidates", default=",".join(CANDIDATES),
                    help=f"comma list from: {', '.join(CANDIDATES)}")
    ap.add_argument("--out", type=Path, default=Path("eval_results.json"))
    ap.add_argument("--summary-md", type=Path, default=None)
    args = ap.parse_args(argv)

    cands = [c.strip() for c in args.candidates.split(",") if c.strip()]
    unknown = [c for c in cands if c not in CANDIDATES]
    if unknown:
        ap.error(f"unknown candidate(s): {unknown}")
    res = run(args.data_dir, _parse_years(args.years), cands)
    args.out.write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    if args.summary_md:
        args.summary_md.write_text(md)
    gh = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh:
        with open(gh, "a", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
