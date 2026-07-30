"""
Pluggable fraud scoring.

Right now this is a lightweight heuristic scorer that computes a fraud
probability and predicts one of the four fraud types
(``card_testing``, ``burst``, ``geo_jump``, ``bot``). It's designed to be
swapped out for the real XGBoost model from ``fraud_detector_dev.ipynb``:
train the model in the notebook, dump it via ``joblib``, and replace
:func:`score_transaction` with an inference call.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points in kilometres."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Per-user rolling state
# ---------------------------------------------------------------------------

@dataclass
class UserState:
    recent_amounts: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    recent_timestamps: Deque[datetime] = field(default_factory=lambda: deque(maxlen=20))
    recent_devices: Deque[str] = field(default_factory=lambda: deque(maxlen=20))


class FraudScorer:
    """Rolling per-user fraud scorer.

    Call :meth:`score` with each transaction as it arrives; the scorer updates
    its rolling state and returns a (probability, predicted_fraud_type) tuple.
    """

    def __init__(self, users: List[dict]):
        self._users_by_id: Dict[str, dict] = {u["user_id"]: u for u in users}
        self._state: Dict[str, UserState] = defaultdict(UserState)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def score(self, txn: dict) -> Tuple[float, Optional[str]]:
        user = self._users_by_id.get(txn["user_id"])
        if user is None:
            return 0.0, None

        state = self._state[txn["user_id"]]

        # Per-signal scores in [0, 1] ----------------------------------
        s_card_testing = self._score_card_testing(txn, user, state)
        s_burst = self._score_burst(txn, state)
        s_geo_jump = self._score_geo_jump(txn, user)
        s_bot = self._score_bot(txn, state)

        signals = {
            "card_testing": s_card_testing,
            "burst": s_burst,
            "geo_jump": s_geo_jump,
            "bot": s_bot,
        }
        predicted_type = max(signals, key=signals.get)
        max_signal = signals[predicted_type]

        # Squash the max signal through a sigmoid centred on 0.4 so a strong
        # single signal drives high probability but noise stays low.
        probability = _sigmoid((max_signal - 0.4) * 6.0)

        self._update_state(txn, state)

        # Only surface a predicted fraud type if the confidence is meaningful.
        if probability < 0.35:
            predicted_type = None
        return round(probability, 3), predicted_type

    # ------------------------------------------------------------------
    # Signal computations
    # ------------------------------------------------------------------
    def _score_card_testing(self, txn: dict, user: dict, state: UserState) -> float:
        avg = max(user["avg_transaction_amount"], 1.0)
        small_amount = txn["amount"] < min(5.0, avg * 0.1)
        recent_small = sum(1 for a in state.recent_amounts if a < 5.0)
        if not small_amount and recent_small == 0:
            return 0.0
        # Boost when we see multiple small amounts in a row.
        return min(1.0, 0.4 * float(small_amount) + 0.15 * recent_small)

    def _score_burst(self, txn: dict, state: UserState) -> float:
        if not state.recent_timestamps:
            return 0.0
        ts: datetime = txn["timestamp"]
        recent = [t for t in state.recent_timestamps if (ts - t).total_seconds() <= 60]
        # 5+ transactions in the last 60s is very bursty.
        return min(1.0, len(recent) / 5.0)

    def _score_geo_jump(self, txn: dict, user: dict) -> float:
        home = user["home_location"]
        loc = txn["location"]
        dist_km = _haversine_km(
            float(home["latitude"]),
            float(home["longitude"]),
            float(loc["latitude"]),
            float(loc["longitude"]),
        )
        # 0 at 0km, ~0.5 at 500km, ~1.0 at >2000km.
        return min(1.0, dist_km / 2000.0)

    def _score_bot(self, txn: dict, state: UserState) -> float:
        if len(state.recent_amounts) < 3 or len(state.recent_timestamps) < 3:
            return 0.0

        amounts = list(state.recent_amounts)[-3:] + [txn["amount"]]
        identical = len(set(round(a, 2) for a in amounts)) == 1

        times = list(state.recent_timestamps)[-3:] + [txn["timestamp"]]
        gaps = [(times[i + 1] - times[i]).total_seconds() for i in range(len(times) - 1)]
        if not gaps:
            return 0.0
        mean_gap = sum(gaps) / len(gaps)
        variance = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        regular = variance < 4.0 and mean_gap < 120.0  # small variance, fast cadence

        new_device = txn["device_id"] not in state.recent_devices and bool(state.recent_devices)

        return 0.55 * float(identical) + 0.35 * float(regular) + 0.1 * float(new_device)

    # ------------------------------------------------------------------
    def _update_state(self, txn: dict, state: UserState) -> None:
        state.recent_amounts.append(txn["amount"])
        state.recent_timestamps.append(txn["timestamp"])
        state.recent_devices.append(txn["device_id"])


def score_transactions(scorer: FraudScorer, txns: List[dict]) -> List[dict]:
    """Attach ``fraud_probability`` and ``predicted_fraud_type`` to each txn."""
    for txn in txns:
        prob, ptype = scorer.score(txn)
        txn["fraud_probability"] = prob
        txn["predicted_fraud_type"] = ptype
    return txns
