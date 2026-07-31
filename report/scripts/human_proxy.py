"""Human-proxy opponents for Agent96 hyperparameter evaluation.

These opponents simulate human-like negotiation behavior:
- Stochastic offer selection (not always the optimal offer)
- Response to concessions (reciprocate when opponent moves toward them)
- Varied styles (aggressive, cooperative, balanced, erratic)
- Deadline pressure (concede more as time runs out)
- Emotional anchoring (reject-then-concede patterns)

Based on behavioral patterns from:
- Baarslag et al. (AAMAS 2013) - human negotiation heuristics
- Aydogan et al. (HAN workshops) - human negotiation patterns
- Oshrat et al. (IJCAI 2009) - stochastic negotiation strategies
"""

from __future__ import annotations

import hashlib
import math
import random as stdlib_random
from typing import Any

from negmas.common import Outcome
from negmas.sao.common import SAOResponse, SAOState, ResponseType
from negmas.sao.negotiators.base import SAOCallNegotiator


class HumanProxyNegotiator(SAOCallNegotiator):
    """Base class for human-like opponents with configurable style.

    Unlike bot opponents, this agent:
    1. Picks from a probability distribution over offers (not just argmax)
    2. Responds to opponent concessions (reciprocity)
    3. Has an aspirational target that decays with deadline pressure
    4. Sometimes makes suboptimal emotional decisions
    """

    def __init__(
        self,
        style: str = "balanced",
        stubbornness: float = 0.5,       # 0=very flexible, 1=very stubborn
        reciprocity: float = 0.6,        # how much to reciprocate concessions
        noise: float = 0.15,             # offer selection noise
        deadline_pressure: float = 0.7,  # how much deadline affects behavior
        anchoring_rounds: int = 3,       # rounds of opening anchoring
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.style = style
        self.stubbornness = stubbornness
        self.reciprocity = reciprocity
        self.noise = noise
        self.deadline_pressure = deadline_pressure
        self.anchoring_rounds = anchoring_rounds
        self._rng = stdlib_random.Random(seed)

        self._ranked: list[tuple[Outcome, float]] = []
        self._best_util = 0.0
        self._worst_util = 0.0
        self._util_range = 1.0
        self._reserved = 0.0
        self._opponent_history: list[tuple[float, Outcome, float]] = []
        self._my_last_offer: Outcome | None = None
        self._my_best_offered_util: float = 0.0
        self._step = 0
        self._initialized = False

    def _init_outcomes(self):
        if self._initialized or self.ufun is None or self.nmi is None:
            return
        self._initialized = True
        outcomes = list(self.nmi.outcome_space.enumerate())
        self._ranked = sorted(
            [(o, float(self.ufun(o))) for o in outcomes],
            key=lambda x: x[1], reverse=True,
        )
        self._best_util = self._ranked[0][1] if self._ranked else 0.0
        self._worst_util = self._ranked[-1][1] if self._ranked else 0.0
        self._util_range = max(1e-9, self._best_util - self._worst_util)
        rv = getattr(self.ufun, "reserved_value", 0.0)
        self._reserved = float(rv) if rv is not None else 0.0

    def __call__(self, state: SAOState, dest: str | None = None) -> SAOResponse:
        self._init_outcomes()
        self._step = state.step
        offer = state.current_offer

        # Track opponent
        if offer is not None and self.ufun is not None:
            t = self._relative_time(state)
            u = float(self.ufun(offer))
            self._opponent_history.append((t, offer, u))

        # Decide accept or counter
        if offer is not None and self._should_accept(offer, state):
            return SAOResponse(
                ResponseType.ACCEPT_OFFER, outcome=offer,
                data={"text": self._human_text("accept", state)},
            )

        counter = self._select_offer(state)
        self._my_last_offer = counter
        if counter is not None:
            u = float(self.ufun(counter)) if self.ufun else 0.0
            self._my_best_offered_util = max(self._my_best_offered_util, u)
        return SAOResponse(
            ResponseType.REJECT_OFFER, outcome=counter,
            data={"text": self._human_text("counter", state)},
        )

    def _relative_time(self, state: SAOState) -> float:
        if self.nmi is not None and self.nmi.n_steps:
            return max(0.0, min(1.0, state.step / max(1, self.nmi.n_steps)))
        return getattr(state, "relative_time", 0.0) or 0.0

    def _aspiration(self, t: float) -> float:
        """Target utility that decays with time pressure."""
        # Human-like: stubborn early, then drops near deadline
        pressure = self.deadline_pressure
        if t < 0.3:
            # Anchoring phase: aim high
            return self._best_util - 0.05 * self._util_range
        elif t < 0.7:
            # Mid: gradual concession based on stubbornness
            progress = (t - 0.3) / 0.4
            decay = progress ** (1.0 + 2.0 * self.stubbornness)
            target_range = (1.0 - self.stubbornness * 0.4) * self._util_range
            return self._best_util - decay * target_range * 0.3
        else:
            # Late: deadline pressure kicks in
            progress = (t - 0.7) / 0.3
            decay = progress ** (0.8 + pressure * 0.5)
            floor = self._reserved + 0.15 * self._util_range
            mid_target = self._best_util - 0.3 * self._util_range
            return mid_target - decay * (mid_target - floor)

    def _should_accept(self, offer: Outcome, state: SAOState) -> bool:
        if self.ufun is None:
            return False
        u = float(self.ufun(offer))
        t = self._relative_time(state)
        target = self._aspiration(t)

        # Basic: accept if above aspiration
        if u >= target:
            return True

        # Near deadline: accept if above reserved + small margin
        if t >= 0.92 and u >= self._reserved + 0.08 * self._util_range:
            return True

        # Reciprocity: if opponent conceded significantly, lower threshold
        if len(self._opponent_history) >= 3:
            recent_u = [h[2] for h in self._opponent_history[-3:]]
            improvement = recent_u[-1] - recent_u[0]
            if improvement < -0.05 * self._util_range:  # opponent gave us more
                adjusted_target = target - self.reciprocity * abs(improvement) * 0.5
                if u >= adjusted_target:
                    return True

        # Random acceptance near threshold (human imperfection)
        if u >= target - 0.03 * self._util_range:
            if self._rng.random() < 0.15 * (1.0 + t):
                return True

        return False

    def _select_offer(self, state: SAOState) -> Outcome | None:
        if not self._ranked:
            return None
        t = self._relative_time(state)

        # Anchoring phase: always offer near-best
        if self._step < self.anchoring_rounds:
            top_n = max(1, int(3 + self.noise * 10))
            pool = self._ranked[:top_n]
            return self._rng.choice(pool)[0]

        target = self._aspiration(t)

        # Reciprocity adjustment: if opponent conceded, concede back
        reciprocal_bonus = 0.0
        if len(self._opponent_history) >= 2:
            prev_u = self._opponent_history[-2][2]
            curr_u = self._opponent_history[-1][2]
            improvement = curr_u - prev_u  # positive = opponent giving us more
            if improvement < -0.02 * self._util_range:
                # Opponent hardened — we stay firm
                reciprocal_bonus = 0.02 * self._util_range
            elif improvement > 0.02 * self._util_range:
                # Opponent conceded — we reciprocate
                reciprocal_bonus = -self.reciprocity * improvement * 0.4

        adjusted_target = target + reciprocal_bonus

        # Build candidate pool
        candidates = [
            (o, u) for o, u in self._ranked
            if u >= max(adjusted_target - self.noise * self._util_range, self._reserved)
        ]
        if not candidates:
            candidates = [(o, u) for o, u in self._ranked if u >= self._reserved]
        if not candidates:
            candidates = self._ranked[:3]

        # Stochastic selection with softmax-like weighting
        if len(candidates) == 1:
            return candidates[0][0]

        # Weight by utility with noise
        weights = []
        for o, u in candidates:
            base_w = (u - self._worst_util) / self._util_range
            # Bonus for offers similar to opponent's recent (human-like compromise)
            opp_fit = self._opponent_fit(o) if self._opponent_history else 0.0
            w = base_w + 0.3 * opp_fit + self._rng.gauss(0, self.noise)
            weights.append(max(0.01, w))

        total = sum(weights)
        r = self._rng.random() * total
        cumulative = 0.0
        for (o, u), w in zip(candidates, weights):
            cumulative += w
            if cumulative >= r:
                return o
        return candidates[-1][0]

    def _opponent_fit(self, outcome: Outcome) -> float:
        """How similar is this offer to what the opponent has been offering?"""
        if not self._opponent_history:
            return 0.0
        recent = self._opponent_history[-min(4, len(self._opponent_history)):]
        best_sim = 0.0
        for _, opp_offer, _ in recent:
            matching = sum(1 for a, b in zip(outcome, opp_offer) if a == b)
            sim = matching / max(1, len(outcome))
            best_sim = max(best_sim, sim)
        return best_sim

    def _human_text(self, intent: str, state: SAOState) -> str:
        """Simple template text — these are proxy opponents, not the real agent."""
        t = self._relative_time(state)
        if intent == "accept":
            return self._rng.choice([
                "Okay, I can work with that.",
                "That seems fair. Let's go with it.",
                "Alright, deal.",
                "I think we can agree on this.",
            ])
        if self._step < self.anchoring_rounds:
            return self._rng.choice([
                "Here's what I'm looking for.",
                "I think this is a fair starting point.",
                "Let me propose something.",
            ])
        if t > 0.85:
            return self._rng.choice([
                "We're running out of time. How about this?",
                "I really need to wrap this up.",
                "Last offer — can we close on this?",
                "I've moved a lot. Please consider this seriously.",
            ])
        return self._rng.choice([
            "How about we try this instead?",
            "I can move a bit on this.",
            "Would this work better for you?",
            "I'm trying to find middle ground here.",
            "I need you to work with me on this.",
            "This doesn't quite work for me. What about this?",
        ])


# --------------------------------------------------------------------------
# Predefined human-like styles
# --------------------------------------------------------------------------

class AggressiveHuman(HumanProxyNegotiator):
    """Stubborn, anchors hard, slow to concede, deadline pressure forces acceptance."""
    def __init__(self, **kwargs):
        kwargs.setdefault("style", "aggressive")
        kwargs.setdefault("stubbornness", 0.85)
        kwargs.setdefault("reciprocity", 0.25)
        kwargs.setdefault("noise", 0.08)
        kwargs.setdefault("deadline_pressure", 0.9)
        kwargs.setdefault("anchoring_rounds", 5)
        super().__init__(**kwargs)


class CooperativeHuman(HumanProxyNegotiator):
    """Flexible, reciprocates quickly, aims for fair deals."""
    def __init__(self, **kwargs):
        kwargs.setdefault("style", "cooperative")
        kwargs.setdefault("stubbornness", 0.25)
        kwargs.setdefault("reciprocity", 0.85)
        kwargs.setdefault("noise", 0.20)
        kwargs.setdefault("deadline_pressure", 0.5)
        kwargs.setdefault("anchoring_rounds", 2)
        super().__init__(**kwargs)


class BalancedHuman(HumanProxyNegotiator):
    """Middle-of-the-road human — the default."""
    def __init__(self, **kwargs):
        kwargs.setdefault("style", "balanced")
        kwargs.setdefault("stubbornness", 0.50)
        kwargs.setdefault("reciprocity", 0.60)
        kwargs.setdefault("noise", 0.15)
        kwargs.setdefault("deadline_pressure", 0.70)
        kwargs.setdefault("anchoring_rounds", 3)
        super().__init__(**kwargs)


class ErraticHuman(HumanProxyNegotiator):
    """Unpredictable — high noise, inconsistent reciprocity."""
    def __init__(self, **kwargs):
        kwargs.setdefault("style", "erratic")
        kwargs.setdefault("stubbornness", 0.45)
        kwargs.setdefault("reciprocity", 0.35)
        kwargs.setdefault("noise", 0.35)
        kwargs.setdefault("deadline_pressure", 0.80)
        kwargs.setdefault("anchoring_rounds", 2)
        super().__init__(**kwargs)


class HardlinerHuman(HumanProxyNegotiator):
    """Extreme hardliner — barely concedes, high anchoring, low reciprocity."""
    def __init__(self, **kwargs):
        kwargs.setdefault("style", "hardliner")
        kwargs.setdefault("stubbornness", 0.95)
        kwargs.setdefault("reciprocity", 0.10)
        kwargs.setdefault("noise", 0.05)
        kwargs.setdefault("deadline_pressure", 0.95)
        kwargs.setdefault("anchoring_rounds", 8)
        super().__init__(**kwargs)
