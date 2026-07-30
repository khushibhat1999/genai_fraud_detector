"""
Synthetic real-time transaction stream.

Generates a mix of normal and fraudulent transactions in-memory so the
dashboard has something to visualize without needing MongoDB running.
The fraud injection strategies mirror the ones in ``fraud_detector_dev.ipynb``:
``card_testing``, ``burst``, ``geo_jump``, and ``bot``.

When you're ready to plug in the real data source (MongoDB / Kafka / etc.),
swap out :func:`TransactionStream.next_batch` with your own implementation
that yields the same transaction dict schema.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
from faker import Faker

fake = Faker()

MERCHANT_CATEGORIES: Dict[str, List[str]] = {
    "grocery": ["Whole Foods", "Trader Joe's", "Safeway"],
    "food": ["McDonald's", "Chipotle", "Starbucks"],
    "retail": ["Amazon", "Target", "Walmart"],
    "transport": ["Uber", "Lyft"],
    "entertainment": ["Netflix", "Spotify"],
}

FRAUD_TYPES = ["card_testing", "burst", "geo_jump", "bot"]


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def _generate_user() -> dict:
    income = random.randint(20_000, 200_000)
    return {
        "user_id": str(uuid.uuid4()),
        "age": random.randint(18, 80),
        "income": income,
        "country": fake.country(),
        "account_age": random.randint(30, 3650),
        "avg_transaction_amount": round(random.uniform(10, income / 1000), 2),
        "device_id": str(uuid.uuid4()),
        "card_id": fake.credit_card_number(),
        "home_location": {
            "city": fake.city(),
            "latitude": float(fake.latitude()),
            "longitude": float(fake.longitude()),
        },
    }


def build_user_pool(n_users: int = 200, seed: Optional[int] = 42) -> List[dict]:
    """Return a stable pool of synthetic users (deterministic for a given seed)."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        Faker.seed(seed)
    return [_generate_user() for _ in range(n_users)]


# ---------------------------------------------------------------------------
# Normal transactions
# ---------------------------------------------------------------------------

def _get_merchant() -> tuple[str, str]:
    category = random.choice(list(MERCHANT_CATEGORIES.keys()))
    merchant = random.choice(MERCHANT_CATEGORIES[category])
    return merchant, category


def _nearby_location(home: dict, jitter: float = 0.02) -> dict:
    return {
        "latitude": float(home["latitude"]) + random.uniform(-jitter, jitter),
        "longitude": float(home["longitude"]) + random.uniform(-jitter, jitter),
        "city": home["city"],
    }


def _generate_amount(avg: float, scale_mult: float = 0.3) -> float:
    amount = np.random.normal(loc=avg, scale=max(avg * scale_mult, 1.0))
    return round(float(max(1.0, amount)), 2)


def _base_transaction(user: dict, timestamp: datetime) -> dict:
    merchant, category = _get_merchant()
    return {
        "transaction_id": str(uuid.uuid4()),
        "user_id": user["user_id"],
        "timestamp": timestamp,
        "merchant": merchant,
        "merchant_category": category,
        "amount": _generate_amount(user["avg_transaction_amount"]),
        "location": _nearby_location(user["home_location"]),
        "device_id": user["device_id"],
        "is_fraud": False,
        "fraud_type": None,
    }


# ---------------------------------------------------------------------------
# Fraud injection strategies (mirroring the notebook)
# ---------------------------------------------------------------------------

def _inject_card_testing(user: dict, base_time: datetime) -> List[dict]:
    """Many small transactions in quick succession (attacker probing a card)."""
    txns: List[dict] = []
    n = random.randint(4, 8)
    for i in range(n):
        txn = _base_transaction(user, base_time + timedelta(seconds=i * random.randint(2, 8)))
        txn["amount"] = round(random.uniform(0.5, 5.0), 2)
        txn["is_fraud"] = True
        txn["fraud_type"] = "card_testing"
        txns.append(txn)
    return txns


def _inject_burst(user: dict, base_time: datetime) -> List[dict]:
    """A burst of normal-sized transactions within seconds of each other."""
    txns: List[dict] = []
    n = random.randint(5, 10)
    for i in range(n):
        txn = _base_transaction(user, base_time + timedelta(seconds=i * random.randint(1, 4)))
        txn["amount"] = _generate_amount(user["avg_transaction_amount"] * 1.2)
        txn["is_fraud"] = True
        txn["fraud_type"] = "burst"
        txns.append(txn)
    return txns


def _inject_geo_jump(user: dict, base_time: datetime) -> List[dict]:
    """A single transaction from a location far from the user's home city."""
    txn = _base_transaction(user, base_time)
    txn["location"] = {
        "latitude": float(fake.latitude()),
        "longitude": float(fake.longitude()),
        "city": fake.city(),
    }
    txn["amount"] = _generate_amount(user["avg_transaction_amount"] * random.uniform(2, 5))
    txn["is_fraud"] = True
    txn["fraud_type"] = "geo_jump"
    return [txn]


def _inject_bot(user: dict, base_time: datetime) -> List[dict]:
    """Robotic pattern: identical amounts on a regular interval, new device."""
    txns: List[dict] = []
    n = random.randint(3, 6)
    bot_amount = round(random.uniform(9.99, 49.99), 2)
    bot_device = str(uuid.uuid4())
    for i in range(n):
        txn = _base_transaction(user, base_time + timedelta(seconds=i * 30))
        txn["amount"] = bot_amount
        txn["device_id"] = bot_device
        txn["is_fraud"] = True
        txn["fraud_type"] = "bot"
        txns.append(txn)
    return txns


_FRAUD_INJECTORS = {
    "card_testing": _inject_card_testing,
    "burst": _inject_burst,
    "geo_jump": _inject_geo_jump,
    "bot": _inject_bot,
}


# ---------------------------------------------------------------------------
# Stream
# ---------------------------------------------------------------------------

@dataclass
class TransactionStream:
    """Iterable-like source of synthetic transactions.

    Parameters
    ----------
    fraud_rate:
        Probability that a given "event" is a fraud burst instead of a normal
        transaction. Fraud events typically expand into multiple transactions.
    users:
        Pool of pre-generated users. If ``None``, a fresh pool is created.
    """

    fraud_rate: float = 0.05
    users: List[dict] = field(default_factory=lambda: build_user_pool())

    def next_batch(self, n: int) -> List[dict]:
        """Return roughly ``n`` new transactions."""
        out: List[dict] = []
        now = datetime.utcnow()
        while len(out) < n:
            user = random.choice(self.users)
            if random.random() < self.fraud_rate:
                fraud_type = random.choice(FRAUD_TYPES)
                out.extend(_FRAUD_INJECTORS[fraud_type](user, now))
            else:
                out.append(_base_transaction(user, now))
        return out[:n] if len(out) > n * 1.5 else out
