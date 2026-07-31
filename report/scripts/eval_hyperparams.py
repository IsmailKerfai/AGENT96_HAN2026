"""Compare a few Agent96 settings with repeatable local negotiations.

The configurable subclass keeps the normal agent code and only replaces the
parts that use values from the tuning dictionary.

Modes:
    grid        test the named configurations
    random      sample configurations from the search ranges
    sensitivity change one setting at a time around the baseline
    all         run all three modes

Usage:
    uv run python report/scripts/eval_hyperparams.py --mode grid --seeds 3
    uv run python report/scripts/eval_hyperparams.py --mode random --n-random 40 --seeds 5
    uv run python report/scripts/eval_hyperparams.py --mode sensitivity --seeds 5
    uv run python report/scripts/eval_hyperparams.py --mode all --seeds 3 --n-random 30
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random as stdlib_random
import sys
import time
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = REPORT_DIR.parent
DATA_DIR = REPORT_DIR / "data"

sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from negmas.helpers import get_class
from negmas.sao import SAOMechanism

from agent96 import (
    Agent96,
    CLOSING_PHASE,
    CONCEDING_OPPONENT,
    COOPERATIVE_OPPONENT,
    EARLY_PHASE,
    HARD_OPPONENT,
    MID_PHASE,
    PANIC_PHASE,
    RANDOM_OPPONENT,
    STUBBORN_OPPONENT,
    UNKNOWN_OPPONENT,
)
from main import calc_scores, load_scenarios
from human_proxy import (
    AggressiveHuman,
    BalancedHuman,
    CooperativeHuman,
    ErraticHuman,
    HardlinerHuman,
)

# ============================================================================
# Baseline config: exact mirror of the hardcoded values in Agent96
# ============================================================================

BASELINE = {
    "phase_cutoffs": {"early": 0.62, "mid": 0.84, "closing": 0.96},
    "base_exponents": {
        STUBBORN_OPPONENT: 3.4,
        HARD_OPPONENT: 3.2,
        CONCEDING_OPPONENT: 3.8,
        COOPERATIVE_OPPONENT: 2.9,
        RANDOM_OPPONENT: 2.8,
        UNKNOWN_OPPONENT: 3.1,
    },
    "velocity": {
        "positive_threshold": 0.02,
        "positive_multiplier": 15.0,
        "negative_threshold": -0.01,
        "negative_multiplier": 10.0,
        "min_exponent": 2.0,
        "max_exponent": 4.5,
        "closing_cap": 2.4,
        "panic_cap": 1.7,
    },
    "floor_margins": {
        EARLY_PHASE: {"default": 0.76, CONCEDING_OPPONENT: 0.82},
        MID_PHASE: {"default": 0.48, CONCEDING_OPPONENT: 0.58},
        CLOSING_PHASE: {"default": 0.36, STUBBORN_OPPONENT: 0.28, HARD_OPPONENT: 0.28},
        PANIC_PHASE: {"default": 0.14, STUBBORN_OPPONENT: 0.08, HARD_OPPONENT: 0.08},
    },
    "acceptance_tolerance": 0.008,
    "score_weights": {
        EARLY_PHASE: {"default": (0.92, 0.05, 0.02, 0.03)},
        MID_PHASE: {
            "default": (0.72, 0.17, 0.07, 0.04),
            CONCEDING_OPPONENT: (0.86, 0.08, 0.04, 0.03),
        },
        CLOSING_PHASE: {
            "default": (0.50, 0.32, 0.11, 0.07),
            STUBBORN_OPPONENT: (0.40, 0.40, 0.13, 0.07),
            HARD_OPPONENT: (0.40, 0.40, 0.13, 0.07),
            CONCEDING_OPPONENT: (0.66, 0.20, 0.08, 0.06),
        },
        PANIC_PHASE: {
            "default": (0.34, 0.45, 0.14, 0.07),
            STUBBORN_OPPONENT: (0.22, 0.56, 0.15, 0.07),
            HARD_OPPONENT: (0.22, 0.56, 0.15, 0.07),
        },
    },
    "bonuses": {"variety": 0.04, "concealment": 0.03, "equivalent_band": 0.025},
    "visible_movement": {
        "disable_after": 0.82,
        "early_utility_slack": 0.045,
        "late_utility_slack": 0.070,
        "early_score_slack": 0.045,
        "late_score_slack": 0.070,
        "min_distance": 0.20,
        "top_k": 48,
    },
    "pool_sizes": {EARLY_PHASE: 24, MID_PHASE: 80, CLOSING_PHASE: 512, PANIC_PHASE: 512},
    "classification": {
        "cooperative_target_bonus": 0.04,
        "stubborn_unique_ratio": 0.25,
        "stubborn_improvement": 0.04,
        "conceding_improvement": 0.12,
        "random_unique_ratio": 0.75,
        "random_spread": 0.35,
        "hard_reserved_margin": 0.12,
    },
}


# ============================================================================
# Search space: param_path → (low, high) for random sampling
# ============================================================================

SEARCH_SPACE = {
    # Phase cutoffs (must stay ordered: early < mid < closing < 1.0)
    "phase_cutoffs.early": (0.45, 0.72),
    "phase_cutoffs.mid": (0.72, 0.92),
    "phase_cutoffs.closing": (0.90, 0.98),

    # Concession exponents (higher = more stubborn / concedes later)
    "base_exponents.stubborn": (2.5, 4.5),
    "base_exponents.hard_competitor": (2.2, 4.2),
    "base_exponents.conceding": (3.0, 5.0),
    "base_exponents.cooperative": (2.0, 3.8),
    "base_exponents.random": (2.0, 3.5),
    "base_exponents.unknown": (2.2, 4.0),

    # Velocity adaptation
    "velocity.positive_multiplier": (5.0, 25.0),
    "velocity.negative_multiplier": (4.0, 20.0),
    "velocity.closing_cap": (1.8, 3.0),
    "velocity.panic_cap": (1.2, 2.2),

    # Floor margins (fraction of utility range above reserved value)
    "floor_margins.early.default": (0.65, 0.90),
    "floor_margins.mid.default": (0.35, 0.65),
    "floor_margins.closing.default": (0.20, 0.45),
    "floor_margins.panic.default": (0.05, 0.22),

    # Acceptance
    "acceptance_tolerance": (0.005, 0.04),

    # Bonuses
    "bonuses.variety": (0.01, 0.08),
    "bonuses.concealment": (0.01, 0.06),
    "bonuses.equivalent_band": (0.005, 0.05),

    # Pool sizes
    "pool_sizes.mid": (40, 200),
    "pool_sizes.closing": (200, 1024),

    # Classification thresholds
    "classification.conceding_improvement": (0.06, 0.20),
    "classification.stubborn_unique_ratio": (0.15, 0.40),
    "classification.hard_reserved_margin": (0.06, 0.20),
}


# ============================================================================
# Utilities
# ============================================================================

def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def set_nested(config: dict, path: str, value) -> dict:
    """Set a value at a dot-separated path in a nested dict."""
    config = copy.deepcopy(config)
    keys = path.split(".")
    d = config
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value
    return config


def get_nested(config: dict, path: str):
    """Get a value at a dot-separated path."""
    d = config
    for k in path.split("."):
        d = d[k]
    return d


def config_hash(config: dict) -> str:
    """Short hash of a config for deduplication."""
    return hashlib.md5(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:8]


# ============================================================================
# ConfigurableAgent96: thin subclass, overrides ONLY config-returning methods
# ============================================================================

class ConfigurableAgent96(Agent96):
    """Agent96 with values supplied by an evaluation configuration."""

    def __init__(self, tuning_config: dict | None = None, **kwargs):
        kwargs.setdefault("use_llm_text", False)
        kwargs.setdefault("use_llm_social", False)
        kwargs.setdefault("use_llm_reasoning", False)
        super().__init__(**kwargs)
        self._tuning = copy.deepcopy(tuning_config or BASELINE)

    def _phase(self, t: float, opponent_type: str | None = None) -> str:
        c = self._tuning["phase_cutoffs"]
        if t < c["early"]:
            return EARLY_PHASE
        if t < c["mid"]:
            return MID_PHASE
        if t < c["closing"]:
            return CLOSING_PHASE
        return PANIC_PHASE

    def _floor_margin(self, t: float, opponent_type: str) -> float:
        phase = self._phase(t)
        margins = self._tuning["floor_margins"][phase]
        return margins.get(opponent_type, margins["default"])

    def _score_weights(self, t: float, opponent_type: str) -> tuple[float, float, float, float]:
        phase = self._phase(t)
        weights = self._tuning["score_weights"][phase]
        return weights.get(opponent_type, weights["default"])

    def _adaptive_exponent(self, t: float, opponent_type: str, phase: str) -> float:
        cfg = self._tuning["velocity"]
        base = self._tuning["base_exponents"].get(
            opponent_type, self._tuning["base_exponents"][UNKNOWN_OPPONENT]
        )
        if len(self._opponent_history) >= 4:
            recent = self._opponent_history[-min(8, len(self._opponent_history)):]
            utilities = [u for _, _, u in recent]
            velocity = (utilities[-1] - utilities[0]) / max(1, len(utilities) - 1)
            norm_vel = velocity / self._utility_range
            if norm_vel > cfg["positive_threshold"]:
                base = min(cfg["max_exponent"], base + norm_vel * cfg["positive_multiplier"])
            elif norm_vel < cfg["negative_threshold"]:
                base = max(cfg["min_exponent"], base + norm_vel * cfg["negative_multiplier"])
        if phase == CLOSING_PHASE:
            base = min(base, cfg["closing_cap"])
        elif phase == PANIC_PHASE:
            base = min(base, cfg["panic_cap"])
        return base

    def _should_accept(self, offer, state) -> bool:
        offer_utility = self._utility(offer)
        reserved = self._reserved_value()
        if offer_utility <= reserved:
            return False
        current_target = self._target_utility(state)
        planned_next = self._select_offer(state, for_acceptance=True)
        planned_utility = self._utility(planned_next)
        tolerance = self._tuning["acceptance_tolerance"] * self._utility_range
        if offer_utility + tolerance >= current_target:
            return True
        if planned_next is not None and offer_utility + tolerance >= planned_utility:
            return True
        t = self._relative_time(state)
        opponent_type = self._opponent_type()
        if t >= 0.96:
            return offer_utility >= reserved + self._floor_margin(t, opponent_type) * self._utility_range
        if t >= 0.86 and opponent_type in (STUBBORN_OPPONENT, HARD_OPPONENT):
            return offer_utility >= reserved + self._floor_margin(t, opponent_type) * self._utility_range
        return False

    def _select_offer(self, state, for_acceptance: bool = False):
        if not self._ranked_outcomes:
            return None
        t = self._relative_time(state)
        opponent_type = self._opponent_type()
        phase = self._phase(t)
        target = self._target_utility(state, future=0.03 if for_acceptance else 0.0)
        reserved_floor = self._reserved_value() + self._floor_margin(t, opponent_type) * self._utility_range
        candidates = (
            [item for item in self._ranked_outcomes if item[1] >= target]
            or [item for item in self._ranked_outcomes if item[1] >= reserved_floor]
            or self._ranked_outcomes[:1]
        )
        pool_size = self._tuning["pool_sizes"].get(phase, 512)
        pool = candidates[: min(pool_size, len(candidates))]
        if for_acceptance:
            return pool[0][0]

        stubborn_compromise = self._stubborn_compromise_offer(t, opponent_type, reserved_floor)
        if stubborn_compromise is not None:
            return stubborn_compromise

        bonuses = self._tuning["bonuses"]
        scored = []
        for outcome, utility in pool:
            own_score = (utility - self._worst_utility) / self._utility_range
            human_score = self._human_acceptability(outcome)
            concession_fit = self._opponent_concession_fit(outcome)
            domain_score = self._domain_score(outcome)
            variety = 0.0 if outcome == self._last_offer else self._stable_jitter(outcome)
            concealment = self._concealment_score(outcome, state)
            own_weight, human_weight, fit_weight, domain_weight = self._score_weights(t, opponent_type)
            score = (
                own_weight * own_score
                + human_weight * human_score
                + fit_weight * concession_fit
                + domain_weight * domain_score
                + bonuses["variety"] * variety
                + bonuses["concealment"] * concealment
            )
            scored.append((score, utility, outcome))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        movement = self._visible_movement_choice(state, scored, reserved_floor)
        if movement is not None:
            return movement

        best = scored[0]
        band_slack = bonuses["equivalent_band"]
        if t < 0.85 and len(scored) >= 3:
            band = [s for s in scored if s[0] >= best[0] - band_slack]
            if len(band) >= 2:
                return band[state.step % len(band)][2]
        return best[2]

    def _visible_movement_choice(self, state, scored, reserved_floor):
        cfg = self._tuning["visible_movement"]
        if self._last_offer is None or len(scored) < 2:
            return None
        t = self._relative_time(state)
        if t >= cfg["disable_after"]:
            return None
        best_score, best_utility, best_outcome = scored[0]
        if best_outcome != self._last_offer and self._outcome_distance(best_outcome, self._last_offer) >= cfg["min_distance"]:
            return None
        early = t < self._tuning["phase_cutoffs"]["early"]
        utility_slack = (cfg["early_utility_slack"] if early else cfg["late_utility_slack"]) * self._utility_range
        score_slack = cfg["early_score_slack"] if early else cfg["late_score_slack"]
        utility_floor = max(reserved_floor, best_utility - utility_slack)
        recent_offer = getattr(state, "current_offer", None)
        eligible = [
            (score, utility, outcome)
            for score, utility, outcome in scored[: min(cfg["top_k"], len(scored))]
            if outcome != self._last_offer
            and utility >= utility_floor
            and score >= best_score - score_slack
            and self._outcome_distance(outcome, self._last_offer) >= cfg["min_distance"]
        ]
        if not eligible:
            return None

        def movement_score(item):
            score, utility, outcome = item
            visible_change = self._outcome_distance(outcome, self._last_offer)
            human_fit = self._human_acceptability(outcome)
            recent_fit = self._outcome_similarity(outcome, recent_offer) if recent_offer is not None else 0.0
            jitter = self._stable_jitter((state.step, outcome))
            return (
                0.42 * visible_change + 0.24 * human_fit + 0.18 * recent_fit
                + 0.10 * ((utility - utility_floor) / self._utility_range) + 0.06 * jitter,
                utility, score,
            )
        return max(eligible, key=movement_score)[2]

    def _opponent_type(self) -> str:
        if len(self._opponent_history) < 4:
            return self._social_opponent_type() or UNKNOWN_OPPONENT
        cfg = self._tuning["classification"]
        utilities = [item[2] for item in self._opponent_history]
        offers = [item[1] for item in self._opponent_history]
        unique_ratio = len(set(offers)) / len(offers)
        first_avg = sum(utilities[: max(2, len(utilities) // 3)]) / max(2, len(utilities) // 3)
        last_slice = utilities[-max(2, len(utilities) // 3):]
        last_avg = sum(last_slice) / len(last_slice)
        normalized_improvement = (last_avg - first_avg) / self._utility_range
        best_seen = max(utilities)
        t = self._opponent_history[-1][0]
        current_target = self._best_utility - (t ** 3.0) * (
            self._best_utility - (self._reserved_value() + 0.25 * self._utility_range)
        )
        if best_seen >= current_target + cfg["cooperative_target_bonus"] * self._utility_range:
            return COOPERATIVE_OPPONENT
        if unique_ratio <= cfg["stubborn_unique_ratio"] and normalized_improvement < cfg["stubborn_improvement"]:
            return STUBBORN_OPPONENT
        if normalized_improvement > cfg["conceding_improvement"]:
            return CONCEDING_OPPONENT
        if unique_ratio >= cfg["random_unique_ratio"] and max(utilities) - min(utilities) > cfg["random_spread"] * self._utility_range:
            return RANDOM_OPPONENT
        if last_avg <= self._reserved_value() + cfg["hard_reserved_margin"] * self._utility_range:
            return HARD_OPPONENT
        social_type = self._social_opponent_type()
        if social_type in (STUBBORN_OPPONENT, COOPERATIVE_OPPONENT, CONCEDING_OPPONENT):
            return social_type
        return UNKNOWN_OPPONENT


# ============================================================================
# Config generators
# ============================================================================

def make_grid_configs() -> dict[str, dict]:
    """Predefined hypothesis configs for grid search."""
    configs = {"baseline": copy.deepcopy(BASELINE)}

    # --- Phase timing ---
    configs["earlier_closing"] = deep_merge(BASELINE, {"phase_cutoffs": {"mid": 0.80, "closing": 0.94}})
    configs["later_closing"] = deep_merge(BASELINE, {"phase_cutoffs": {"mid": 0.87, "closing": 0.97}})
    configs["shorter_early"] = deep_merge(BASELINE, {"phase_cutoffs": {"early": 0.50}})
    configs["longer_early"] = deep_merge(BASELINE, {"phase_cutoffs": {"early": 0.70}})

    # --- Floor margins ---
    configs["lower_late_floor"] = deep_merge(BASELINE, {
        "floor_margins": {
            CLOSING_PHASE: {"default": 0.28, STUBBORN_OPPONENT: 0.20, HARD_OPPONENT: 0.20},
            PANIC_PHASE: {"default": 0.10, STUBBORN_OPPONENT: 0.04, HARD_OPPONENT: 0.04},
        },
    })
    configs["higher_early_floor"] = deep_merge(BASELINE, {
        "floor_margins": {
            EARLY_PHASE: {"default": 0.85, CONCEDING_OPPONENT: 0.90},
            MID_PHASE: {"default": 0.58, CONCEDING_OPPONENT: 0.68},
        },
    })
    configs["aggressive_floor_drop"] = deep_merge(BASELINE, {
        "floor_margins": {
            CLOSING_PHASE: {"default": 0.22, STUBBORN_OPPONENT: 0.15, HARD_OPPONENT: 0.15},
            PANIC_PHASE: {"default": 0.06, STUBBORN_OPPONENT: 0.02, HARD_OPPONENT: 0.02},
        },
    })

    # --- Acceptance tolerance ---
    configs["loose_acceptance"] = deep_merge(BASELINE, {"acceptance_tolerance": 0.025})
    configs["tight_acceptance"] = deep_merge(BASELINE, {"acceptance_tolerance": 0.004})
    configs["very_loose_acceptance"] = deep_merge(BASELINE, {"acceptance_tolerance": 0.035})

    # --- Score weights ---
    configs["more_human_late"] = deep_merge(BASELINE, {
        "score_weights": {
            CLOSING_PHASE: {"default": (0.42, 0.38, 0.12, 0.08)},
            PANIC_PHASE: {"default": (0.28, 0.50, 0.14, 0.08)},
        },
    })
    configs["less_own_weight_early"] = deep_merge(BASELINE, {
        "score_weights": {
            EARLY_PHASE: {"default": (0.85, 0.09, 0.03, 0.03)},
        },
    })
    configs["heavy_human_panic"] = deep_merge(BASELINE, {
        "score_weights": {
            PANIC_PHASE: {
                "default": (0.22, 0.58, 0.12, 0.08),
                STUBBORN_OPPONENT: (0.15, 0.65, 0.13, 0.07),
                HARD_OPPONENT: (0.15, 0.65, 0.13, 0.07),
            },
        },
    })

    # --- Pool sizes ---
    configs["larger_pools"] = deep_merge(BASELINE, {"pool_sizes": {MID_PHASE: 160, CLOSING_PHASE: 768, PANIC_PHASE: 768}})
    configs["smaller_pools"] = deep_merge(BASELINE, {"pool_sizes": {MID_PHASE: 48, CLOSING_PHASE: 256, PANIC_PHASE: 256}})

    # --- Bonuses ---
    configs["less_noise"] = deep_merge(BASELINE, {"bonuses": {"variety": 0.02, "concealment": 0.015, "equivalent_band": 0.012}})
    configs["more_noise"] = deep_merge(BASELINE, {"bonuses": {"variety": 0.06, "concealment": 0.05, "equivalent_band": 0.04}})
    configs["no_concealment"] = deep_merge(BASELINE, {"bonuses": {"concealment": 0.0}})

    # --- Exponents ---
    configs["firmer_early"] = deep_merge(BASELINE, {
        "base_exponents": {
            STUBBORN_OPPONENT: 3.8, HARD_OPPONENT: 3.6, CONCEDING_OPPONENT: 4.2,
            COOPERATIVE_OPPONENT: 3.3, RANDOM_OPPONENT: 3.2, UNKNOWN_OPPONENT: 3.5,
        },
    })
    configs["softer_early"] = deep_merge(BASELINE, {
        "base_exponents": {
            STUBBORN_OPPONENT: 2.8, HARD_OPPONENT: 2.6, CONCEDING_OPPONENT: 3.2,
            COOPERATIVE_OPPONENT: 2.4, RANDOM_OPPONENT: 2.3, UNKNOWN_OPPONENT: 2.6,
        },
    })

    # --- Velocity adaptation ---
    configs["faster_adaptation"] = deep_merge(BASELINE, {
        "velocity": {"positive_multiplier": 22.0, "negative_multiplier": 16.0},
    })
    configs["slower_adaptation"] = deep_merge(BASELINE, {
        "velocity": {"positive_multiplier": 8.0, "negative_multiplier": 5.0},
    })
    configs["lower_panic_cap"] = deep_merge(BASELINE, {
        "velocity": {"panic_cap": 1.3, "closing_cap": 2.0},
    })

    # --- Classification ---
    configs["easier_conceding_detect"] = deep_merge(BASELINE, {
        "classification": {"conceding_improvement": 0.08},
    })
    configs["stricter_stubborn_detect"] = deep_merge(BASELINE, {
        "classification": {"stubborn_unique_ratio": 0.18, "stubborn_improvement": 0.02},
    })

    # --- Combinations (promising multi-param hypotheses) ---
    configs["deal_closer"] = deep_merge(BASELINE, {
        "acceptance_tolerance": 0.025,
        "floor_margins": {
            CLOSING_PHASE: {"default": 0.28},
            PANIC_PHASE: {"default": 0.08},
        },
        "score_weights": {
            PANIC_PHASE: {"default": (0.26, 0.52, 0.14, 0.08)},
        },
    })
    configs["utility_maximizer"] = deep_merge(BASELINE, {
        "acceptance_tolerance": 0.008,
        "base_exponents": {
            STUBBORN_OPPONENT: 3.8, HARD_OPPONENT: 3.6, UNKNOWN_OPPONENT: 3.5,
        },
        "floor_margins": {
            EARLY_PHASE: {"default": 0.85},
            MID_PHASE: {"default": 0.58},
        },
    })
    configs["balanced_aggressive"] = deep_merge(BASELINE, {
        "phase_cutoffs": {"early": 0.55, "mid": 0.82, "closing": 0.95},
        "base_exponents": {
            STUBBORN_OPPONENT: 3.6, HARD_OPPONENT: 3.4, UNKNOWN_OPPONENT: 3.3,
        },
        "acceptance_tolerance": 0.020,
        "floor_margins": {
            CLOSING_PHASE: {"default": 0.30, STUBBORN_OPPONENT: 0.22, HARD_OPPONENT: 0.22},
            PANIC_PHASE: {"default": 0.10, STUBBORN_OPPONENT: 0.05, HARD_OPPONENT: 0.05},
        },
    })

    return configs


def _apply_search_param(config: dict, param_path: str, value) -> dict:
    """Apply a single search-space parameter to a config."""
    # Map flat search-space keys to nested config paths
    mapping = {
        "phase_cutoffs.early": lambda c, v: set_nested(c, "phase_cutoffs.early", v),
        "phase_cutoffs.mid": lambda c, v: set_nested(c, "phase_cutoffs.mid", v),
        "phase_cutoffs.closing": lambda c, v: set_nested(c, "phase_cutoffs.closing", v),
        "base_exponents.stubborn": lambda c, v: _set_exp(c, STUBBORN_OPPONENT, v),
        "base_exponents.hard_competitor": lambda c, v: _set_exp(c, HARD_OPPONENT, v),
        "base_exponents.conceding": lambda c, v: _set_exp(c, CONCEDING_OPPONENT, v),
        "base_exponents.cooperative": lambda c, v: _set_exp(c, COOPERATIVE_OPPONENT, v),
        "base_exponents.random": lambda c, v: _set_exp(c, RANDOM_OPPONENT, v),
        "base_exponents.unknown": lambda c, v: _set_exp(c, UNKNOWN_OPPONENT, v),
        "velocity.positive_multiplier": lambda c, v: set_nested(c, "velocity.positive_multiplier", v),
        "velocity.negative_multiplier": lambda c, v: set_nested(c, "velocity.negative_multiplier", v),
        "velocity.closing_cap": lambda c, v: set_nested(c, "velocity.closing_cap", v),
        "velocity.panic_cap": lambda c, v: set_nested(c, "velocity.panic_cap", v),
        "floor_margins.early.default": lambda c, v: _set_floor(c, EARLY_PHASE, "default", v),
        "floor_margins.mid.default": lambda c, v: _set_floor(c, MID_PHASE, "default", v),
        "floor_margins.closing.default": lambda c, v: _set_floor(c, CLOSING_PHASE, "default", v),
        "floor_margins.panic.default": lambda c, v: _set_floor(c, PANIC_PHASE, "default", v),
        "acceptance_tolerance": lambda c, v: _set_top(c, "acceptance_tolerance", v),
        "bonuses.variety": lambda c, v: set_nested(c, "bonuses.variety", v),
        "bonuses.concealment": lambda c, v: set_nested(c, "bonuses.concealment", v),
        "bonuses.equivalent_band": lambda c, v: set_nested(c, "bonuses.equivalent_band", v),
        "pool_sizes.mid": lambda c, v: _set_pool(c, MID_PHASE, int(v)),
        "pool_sizes.closing": lambda c, v: _set_pool(c, CLOSING_PHASE, int(v)),
        "classification.conceding_improvement": lambda c, v: set_nested(c, "classification.conceding_improvement", v),
        "classification.stubborn_unique_ratio": lambda c, v: set_nested(c, "classification.stubborn_unique_ratio", v),
        "classification.hard_reserved_margin": lambda c, v: set_nested(c, "classification.hard_reserved_margin", v),
    }
    fn = mapping.get(param_path)
    if fn is None:
        raise ValueError(f"Unknown param path: {param_path}")
    return fn(config, value)


def _set_exp(c, opp_type, v):
    c = copy.deepcopy(c)
    c["base_exponents"][opp_type] = v
    return c

def _set_floor(c, phase, key, v):
    c = copy.deepcopy(c)
    c["floor_margins"][phase][key] = v
    return c

def _set_pool(c, phase, v):
    c = copy.deepcopy(c)
    c["pool_sizes"][phase] = v
    return c

def _set_top(c, key, v):
    c = copy.deepcopy(c)
    c[key] = v
    return c


def make_random_configs(n: int, rng_seed: int = 42) -> dict[str, dict]:
    """Sample N configs uniformly from the search space."""
    rng = stdlib_random.Random(rng_seed)
    configs = {}
    for i in range(n):
        config = copy.deepcopy(BASELINE)
        params_changed = {}
        for path, (lo, hi) in SEARCH_SPACE.items():
            value = rng.uniform(lo, hi)
            # Integers for pool sizes
            if "pool_sizes" in path:
                value = int(round(value))
            config = _apply_search_param(config, path, value)
            params_changed[path] = round(value, 4) if isinstance(value, float) else value

        # Enforce ordering constraint: early < mid < closing
        cuts = config["phase_cutoffs"]
        if cuts["early"] >= cuts["mid"]:
            cuts["mid"] = cuts["early"] + 0.05
        if cuts["mid"] >= cuts["closing"]:
            cuts["closing"] = min(0.99, cuts["mid"] + 0.04)

        name = f"random_{i:03d}"
        configs[name] = config
    return configs


def make_sensitivity_configs() -> dict[str, dict]:
    """One-at-a-time perturbation: for each parameter, test low and high end."""
    configs = {"baseline": copy.deepcopy(BASELINE)}
    for path, (lo, hi) in SEARCH_SPACE.items():
        baseline_val = None
        try:
            # Get the baseline value for this param
            parts = path.split(".")
            if parts[0] == "base_exponents":
                opp_map = {
                    "stubborn": STUBBORN_OPPONENT, "hard_competitor": HARD_OPPONENT,
                    "conceding": CONCEDING_OPPONENT, "cooperative": COOPERATIVE_OPPONENT,
                    "random": RANDOM_OPPONENT, "unknown": UNKNOWN_OPPONENT,
                }
                baseline_val = BASELINE["base_exponents"].get(opp_map.get(parts[1], parts[1]))
            elif parts[0] == "floor_margins":
                phase_map = {"early": EARLY_PHASE, "mid": MID_PHASE, "closing": CLOSING_PHASE, "panic": PANIC_PHASE}
                baseline_val = BASELINE["floor_margins"][phase_map[parts[1]]][parts[2]]
            elif parts[0] == "pool_sizes":
                phase_map = {"mid": MID_PHASE, "closing": CLOSING_PHASE}
                baseline_val = BASELINE["pool_sizes"][phase_map[parts[1]]]
            else:
                baseline_val = get_nested(BASELINE, path)
        except (KeyError, IndexError):
            baseline_val = (lo + hi) / 2

        # Low end
        low_config = _apply_search_param(copy.deepcopy(BASELINE), path, lo)
        short = path.replace(".", "_")
        configs[f"sens_{short}_low"] = low_config

        # High end
        high_config = _apply_search_param(copy.deepcopy(BASELINE), path, hi)
        configs[f"sens_{short}_high"] = high_config

    return configs


# ============================================================================
# Evaluation runner
# ============================================================================

SCENARIO_NAMES = ["Grocery", "Island", "Trade"]
NLL_OPPONENTS = [
    "examples.nollm.SimpleNeg",
    "examples.nollm.BOANeg",
    "examples.nollm_adapter.TemplateBasedAdapterNegotiator",
]
HUMAN_OPPONENTS = [
    AggressiveHuman,
    CooperativeHuman,
    BalancedHuman,
    ErraticHuman,
    HardlinerHuman,
]
N_STEPS = 100
BASE_SEED = 96


def _make_opponent(opponent_ref, scenario, seed):
    """Create opponent from class path string or direct class."""
    if isinstance(opponent_ref, str):
        cls = get_class(opponent_ref)
        short_name = opponent_ref.split(".")[-1]
        return cls(ufun=scenario.ufuns[0], name=short_name, id="Opponent"), short_name
    else:
        cls = opponent_ref
        short_name = cls.__name__
        return cls(ufun=scenario.ufuns[0], name=short_name, id="Opponent", seed=seed), short_name


def _compute_proxy_metrics(mechanism, agent, opponent):
    """Compute human-relevant proxy metrics beyond raw utility."""
    history = mechanism.history
    metrics = {}

    # 1. Offer diversity: how many unique offers did we make?
    agent_offers = []
    for state in history:
        if state.current_proposer == agent.id and state.current_offer is not None:
            agent_offers.append(state.current_offer)
    n_unique = len(set(agent_offers)) if agent_offers else 0
    n_total = max(1, len(agent_offers))
    metrics["offer_diversity"] = n_unique / n_total
    metrics["n_unique_offers"] = n_unique

    # 2. Concession visibility: did we show visible concessions?
    if agent.ufun and len(agent_offers) >= 2:
        utils = [float(agent.ufun(o)) for o in agent_offers]
        concessions = sum(1 for a, b in zip(utils[:-1], utils[1:]) if b < a - 0.01)
        metrics["concession_count"] = concessions
        metrics["concession_rate"] = concessions / max(1, len(utils) - 1)
    else:
        metrics["concession_count"] = 0
        metrics["concession_rate"] = 0.0

    # 3. Pareto efficiency: if agreement, how close to Pareto front?
    agreement = mechanism.agreement
    if agreement is not None and agent.ufun and opponent.ufun:
        a_u = float(agent.ufun(agreement))
        o_u = float(opponent.ufun(agreement))
        joint = a_u + o_u
        # Find best joint utility in outcome space
        best_joint = 0.0
        for outcome in mechanism.outcome_space.enumerate():
            j = float(agent.ufun(outcome)) + float(opponent.ufun(outcome))
            best_joint = max(best_joint, j)
        metrics["pareto_distance"] = (best_joint - joint) / max(1e-9, best_joint)
        metrics["joint_utility"] = joint
    else:
        metrics["pareto_distance"] = 1.0
        metrics["joint_utility"] = 0.0

    # 4. Normalized steps to agreement
    n_steps = mechanism.nmi.n_steps or 100
    if agreement is not None:
        metrics["steps_normalized"] = mechanism.state.step / n_steps
    else:
        metrics["steps_normalized"] = 1.0

    return metrics


def run_one(config_name, config, scenario_name, scenario, opponent_ref, seed):
    """Run a single negotiation, return result dict with official scoring + proxy metrics."""
    stdlib_random.seed(seed)
    opponent, opp_short = _make_opponent(opponent_ref, scenario, seed)
    agent = ConfigurableAgent96(
        tuning_config=config, ufun=scenario.ufuns[1], name="Agent96", id="Agent96",
    )
    mechanism = SAOMechanism(n_steps=N_STEPS, outcome_space=scenario.outcome_space)
    mechanism.add(opponent)
    mechanism.add(agent)

    t0 = time.perf_counter()
    mechanism.run()
    elapsed = time.perf_counter() - t0

    agreement = mechanism.agreement
    has_agreement = agreement is not None
    agent_utility = float(agent.ufun(agreement)) if has_agreement and agent.ufun else None
    opponent_utility = float(opponent.ufun(agreement)) if has_agreement and opponent.ufun else None

    advantage = deception = score = None
    if has_agreement:
        try:
            scores = calc_scores(mechanism)
            agent_class_name = agent.__class__.__name__
            a96 = scores.get(agent_class_name, {})
            advantage = a96.get("Advavntage")
            deception = a96.get("Deception")
            score = a96.get("Score")
        except Exception:
            pass
    if advantage is None and agent_utility is not None and agent.ufun:
        advantage = agent_utility - float(agent.ufun.reserved_value or 0.0)

    # Proxy metrics
    proxy = _compute_proxy_metrics(mechanism, agent, opponent)

    return {
        "config": config_name,
        "scenario": scenario_name,
        "opponent": opp_short,
        "seed": seed,
        "agreement": has_agreement,
        "agent_utility": agent_utility,
        "opponent_utility": opponent_utility,
        "advantage": advantage,
        "deception": deception,
        "score": score,
        "steps": mechanism.state.step,
        "elapsed_s": round(elapsed, 4),
        **proxy,
    }


def evaluate(configs: dict[str, dict], seeds: list[int], opponents: list) -> pd.DataFrame:
    """Run every configuration, scenario, opponent and seed combination."""
    scenarios = dict(zip(SCENARIO_NAMES, load_scenarios(SCENARIO_NAMES)))
    combos = list(itertools.product(configs.items(), SCENARIO_NAMES, opponents, seeds))
    total = len(combos)
    rows = []
    t0 = time.perf_counter()
    for i, ((cname, cfg), sname, opp, seed) in enumerate(combos, 1):
        if i % 50 == 0 or i == 1 or i == total:
            elapsed = time.perf_counter() - t0
            rate = i / max(0.01, elapsed)
            eta = (total - i) / max(0.01, rate)
            opp_name = opp.split('.')[-1] if isinstance(opp, str) else opp.__name__
            print(f"  [{i:>5}/{total}]  {cname:30s}  {sname:8s}  {opp_name:40s}  ETA {eta:.0f}s")
        rows.append(run_one(cname, cfg, sname, scenarios[sname], opp, seed))
    return pd.DataFrame(rows)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Agent96 hyperparameter evaluation")
    parser.add_argument("--mode", choices=["grid", "random", "sensitivity", "all"], default="grid")
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds (1=fast, 3=decent, 5=thorough)")
    parser.add_argument("--n-random", type=int, default=30, help="Number of random configs to sample")
    parser.add_argument("--output", type=str, default=None, help="CSV output path")
    parser.add_argument("--configs", nargs="*", help="Subset of grid config names to run")
    parser.add_argument(
        "--opponents", choices=["nll", "human", "both"], default="human",
        help="Opponent set: nll (deterministic bots), human (stochastic proxies), both",
    )
    args = parser.parse_args()

    seeds = [BASE_SEED + i * 100 for i in range(args.seeds)]
    DATA_DIR.mkdir(exist_ok=True)
    output_path = args.output or str(DATA_DIR / "eval_results.csv")

    configs: dict[str, dict] = {}
    if args.mode in ("grid", "all"):
        grid = make_grid_configs()
        if args.configs:
            grid = {k: v for k, v in grid.items() if k in args.configs}
        configs.update(grid)
        print(f"Grid configs: {len(grid)}")

    if args.mode in ("random", "all"):
        rand = make_random_configs(args.n_random)
        configs.update(rand)
        print(f"Random configs: {len(rand)}")

    if args.mode in ("sensitivity", "all"):
        sens = make_sensitivity_configs()
        configs.update(sens)
        print(f"Sensitivity configs: {len(sens)}")

    # Select opponents
    opponents: list = []
    if args.opponents in ("nll", "both"):
        opponents.extend(NLL_OPPONENTS)
    if args.opponents in ("human", "both"):
        opponents.extend(HUMAN_OPPONENTS)

    total_runs = len(configs) * len(SCENARIO_NAMES) * len(opponents) * len(seeds)
    opp_names = [o.split('.')[-1] if isinstance(o, str) else o.__name__ for o in opponents]
    print(f"\n{'='*70}")
    print(f"  Agent96 Hyperparameter Evaluation")
    print(f"  Mode: {args.mode} | Configs: {len(configs)} | Seeds: {seeds}")
    print(f"  Scenarios: {SCENARIO_NAMES} | Opponents: {opp_names}")
    print(f"  Total negotiation runs: {total_runs}")
    print(f"{'='*70}\n")

    t0 = time.perf_counter()
    results = evaluate(configs, seeds, opponents)
    total_time = time.perf_counter() - t0

    results.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    print(f"Total time: {total_time:.1f}s ({total_runs / max(0.01, total_time):.1f} runs/sec)")

    # Quick summary
    summary = (
        results.groupby("config", dropna=False)
        .agg(
            agreement_rate=("agreement", "mean"),
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            mean_advantage=("advantage", "mean"),
            mean_deception=("deception", "mean"),
            mean_steps=("steps", "mean"),
        )
        .sort_values("mean_score", ascending=False)
    )
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(f"\n{'='*70}")
    print("TOP 15 CONFIGS (by mean score)")
    print(f"{'='*70}")
    print(summary.head(15).to_string())
    print(f"\n>>> Best: {summary.index[0]}  (score={summary.iloc[0]['mean_score']:.4f} ± {summary.iloc[0]['std_score']:.4f})")

    # Save configs JSON for reproducibility
    config_path = str(DATA_DIR / "eval_configs.json")
    serializable = {}
    for name, cfg in configs.items():
        serializable[name] = json.loads(json.dumps(cfg, default=str))
    with open(config_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Configs saved to: {config_path}")

    return results, summary


if __name__ == "__main__":
    main()
