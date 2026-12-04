"""
Tunable model parameters.

Production defaults mirror the **frozen 2022 winner** from Phase‑3 tuning
(`data/phase3_eval/phase3_report.json`, field ``frozen_winner_config``).

The regression calendar floor is ``Config.master_start_year`` (single source of truth).
See docs/architecture.md Section 10 and docs/todo.md §3.3 for the tuning inventory.
"""
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Optional, Tuple


#: Default time-based holdout for Tier-1 **regression** training (fights on/after this
#: date are excluded from the multinomial fit; ELO still uses full history). Matches the
#: Phase-3 / ``eval-holdout`` protocol in docs. Override via ``--holdout-start``; disable
#: only for shipping / special runs with ``--no-holdout`` on the train command.
DEFAULT_HOLDOUT_START_DATE = date(2023, 1, 1)


@dataclass
class ELOConfig:
    # ELO tuning: k_base and logistic_divisor (see docs/elo-tuning-knobs.md).
    k_base: float = 106.50500479263579
    logistic_divisor: float = 329.05773573398494
    initial_elo: float = 1500.0

    # Cross-promotion ELO discount by tier (fraction of delta above baseline retained).
    # tier_discount[tier_int] -> float in [0, 1]
    tier_discount: Dict[int, float] = field(default_factory=lambda: {
        1: 1.00,   # UFC — no discount
        2: 0.85,   # Major promotions (Bellator, ONE, PFL, RIZIN)
        3: 0.65,   # Regional/minor promotions (Sherdog)
        4: 0.00,   # Combat sports background — no ELO transfer, prior only
    })

    # Kalman process noise: ELO variance added per day of inactivity
    kalman_process_noise: float = 0.006836132715957005

    # Kalman measurement noise: variance scale for each fight observation
    kalman_measurement_noise: float = 1.5123906512158394


@dataclass
class FeatureConfig:
    # Exponential recency decay rate (lambda), applied per fight-equivalent unit.
    # Higher = more weight on recent fights.
    recency_decay_rate: float = 0.16444613466166597

    # Minimum ELO-weighted effective fights before style axes leave cold-start blending.
    min_fights_style_estimate: int = 2


@dataclass
class ModelConfig:
    # Bootstrap resamples for CI computation (each refits on the training set).
    # Refits run once at ``train`` time; ``predict`` applies stored draws only.
    # Lower default keeps training time reasonable; raise for tighter CIs.
    n_bootstrap: int = 200

    # RNG seed for weighted bootstrap resamples (reproducible CIs after retrain).
    bootstrap_seed: int = 42

    # Parallel L-BFGS refits: None = min(n_bootstrap, cpu_count-1); 1 = serial.
    bootstrap_max_workers: Optional[int] = None

    # Two-sided confidence level for intervals (0.10 → 90% CI).
    ci_alpha: float = 0.10

    # Effective sample size below which Cauchy fallback triggers instead of bootstrap.
    cauchy_fallback_threshold: int = 20

    # Cauchy scale parameter used in the fallback CI.
    cauchy_scale: float = 0.15

    # --- Cauchy ELO Monte Carlo (prediction-time; independent ε_a, ε_b per draw) ---
    # For each corner, ε ~ Cauchy(0, γ) in **ELO points**, then elo_draw = μ + ε.
    # γ grows with calendar idle (global last fight → predict date); cap at elo_mc_gamma_max.
    # Formula (idle_years = max(0, days_idle) / 365.25):
    #   γ = min(elo_mc_gamma_max,
    #           elo_mc_gamma_min + elo_mc_gamma_slope_sqrt_year * sqrt(idle_years))
    # Wider intervals when idle is long: larger γ ⇒ fatter Cauchy tails. Not the same as
    # training row recency weights (see ADR-18 / ADR-19).
    elo_mc_n_draws: int = 200
    elo_mc_gamma_min: float = 5.0
    elo_mc_gamma_slope_sqrt_year: float = 25.0
    elo_mc_gamma_max: float = 120.0

    # INERT. Historically the "Huber delta" of a robust loss, but both branches of that
    # loss computed plain cross-entropy, so this value never affected a fit. Kept only
    # because the JSON export (and mma.ai) carry the key. Do not tune it.
    huber_delta: float = 1.2722524258387735

    # L2 regularization weight on raw-space regression coefficients (penalty_mode="uniform").
    # NOTE: this value came out of a Phase-3 sweep whose fits never converged (they stopped
    # at the iteration cap), so it reflects early stopping as much as the penalty. Against a
    # loss summed over ~8.4k fights it is effectively negligible. See
    # docs/hyperparameter-tuning.md ("2026-12 optimizer fix").
    l2_lambda: float = 0.00012812385533133005

    # How the L2 strengths are chosen at train time.
    #   "uniform"         — one ``l2_lambda`` on every raw-space coefficient.
    #   "empirical_bayes" — one prior precision per feature group
    #                       (``src.matchup.interactions.PENALTY_GROUPS``), estimated from the
    #                       training data by evidence maximisation on every retrain
    #                       (``src.model.evidence``). No hand-picked strengths.
    penalty_mode: str = "uniform"

    # Per-feature L2 strengths actually used by the last fit when penalty_mode is
    # "empirical_bayes" (written by training, read by bootstrap refits). None otherwise.
    l2_per_feature: Optional[Tuple[float, ...]] = None

    # --- Penalise standardised coefficients (a different prior; off) -----
    # True = fit on X / column-std AND apply L2 to the *scaled* coefficients, i.e. assume
    # every feature deserves the same penalty per standard deviation. That assumption does
    # not hold for this feature set: ELO should dominate, ``stance_mismatch`` is binary and
    # symmetric (it can only move the method split), age acts nonlinearly, and the SDs
    # drift between retrains. Kept for comparison only.
    #
    # The *speed* benefit people wanted from this flag now comes from
    # ``lbfgs_precondition`` (below), which rescales for the optimiser without changing
    # the objective. Choosing *penalty strengths* from data is ``penalty_mode``.
    #
    # The model has no intercept, so only the scale is ever normalised, never the mean.
    standardize_features: bool = False

    # --- L-BFGS-B (point fit + bootstrap refits align on these defaults) ---
    # Raised above historical 3000 so tuned hyperparameters can converge without
    # hitting the iteration limit.
    lbfgs_max_iter: int = 10_000
    lbfgs_ftol: float = 1e-12
    lbfgs_gtol: float = 1e-7

    # Optimise over X / column_std with the penalty still on raw coefficients: identical
    # objective and minimiser, far better conditioning (the raw path stalled at the
    # iteration cap on every retrain). False reproduces the historical raw path, for
    # evaluations that compare against previously shipped fits only.
    lbfgs_precondition: bool = True

    def elo_mc_gamma_for_days_idle(self, days_idle: int) -> float:
        """
        Cauchy scale **γ** for one corner given calendar days since last fight (any division).

        ``idle_years = max(0, days_idle) / 365.25``;
        ``γ = min(elo_mc_gamma_max, elo_mc_gamma_min + elo_mc_gamma_slope_sqrt_year * sqrt(idle_years))``.
        """
        idle_years = max(0.0, float(days_idle)) / 365.25
        g = self.elo_mc_gamma_min + self.elo_mc_gamma_slope_sqrt_year * math.sqrt(idle_years)
        return min(self.elo_mc_gamma_max, g)


@dataclass
class Config:
    elo: ELOConfig = field(default_factory=ELOConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    #: Single calendar floor for **Tier-1 regression training** (inclusive) and for the
    #: first **expanding walk-forward** training year. Change here only — do not duplicate
    #: year cutoffs elsewhere. ELO construction still uses full fight history.
    master_start_year: int = 2005

    #: ``None`` = no date cut (train on all Tier-1 post-era rows; use sparingly). Default is
    #: :data:`DEFAULT_HOLDOUT_START_DATE`. ``main.py train --holdout-start`` / ``--no-holdout``
    #: override. ELO is always built on full history.
    holdout_start_date: Optional[date] = field(default=DEFAULT_HOLDOUT_START_DATE)
