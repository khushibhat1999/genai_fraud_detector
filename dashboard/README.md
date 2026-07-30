# Real-Time Fraud Monitoring Dashboard

A Streamlit + Plotly dashboard that visualizes a live stream of transactions
and flags likely fraud in real time.

## Panels

1. **Live transaction feed** — the last 25 transactions with an inline
   fraud-probability bar.
2. **Fraud probability** — an average-probability gauge plus a distribution
   histogram across the current buffer.
3. **Flagged transactions** — top transactions above the flag threshold,
   sorted by probability.
4. **Fraud type distribution** — donut chart of predicted fraud types
   (`card_testing`, `burst`, `geo_jump`, `bot`) matching the strategies
   from `fraud_detector_dev.ipynb`.
5. **Geo map** — flagged transactions plotted on a world map, sized by
   amount and colored by predicted fraud type.

## Quick start

```bash
cd dashboard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

## Controls (sidebar)

- **Synthetic user pool size** — how many fake users the stream cycles through.
- **Fraud injection rate** — probability that a generation event is a fraud
  burst instead of a normal transaction.
- **Transactions per refresh** — how many new transactions are added on
  each tick.
- **Refresh interval** — auto-refresh cadence in seconds.
- **Flag threshold** — minimum fraud probability to count as "flagged".
- **Pause / Reset** — halt the stream or wipe the buffer.

## Architecture

```
dashboard/
├── app.py                  # Streamlit UI (this is what you run)
├── transaction_stream.py   # Synthetic transaction generator
├── fraud_scorer.py         # Rolling per-user fraud scorer
├── requirements.txt
└── README.md
```

- `transaction_stream.py` implements the same four fraud-injection
  strategies as the notebook (`card_testing`, `burst`, `geo_jump`, `bot`)
  so the dashboard's synthetic data matches your training distribution.
- `fraud_scorer.py` is a lightweight rolling scorer that computes signals
  per user (amount anomaly, burst density, geo distance from home, bot
  periodicity/device change) and returns a probability + predicted type.

## Plugging in the real XGBoost model

Once the model in `fraud_detector_dev.ipynb` is trained, persist it and
swap the heuristic scorer with a real inference call:

```python
# in fraud_scorer.py
import joblib
_model = joblib.load("model.joblib")

class FraudScorer:
    def score(self, txn):
        features = build_features(txn, self._users_by_id[txn["user_id"]])
        prob = float(_model.predict_proba([features])[0, 1])
        ...
```

The dashboard doesn't need to change — it only depends on
`fraud_probability` and `predicted_fraud_type` being attached to each
transaction dict.

## Connecting to MongoDB instead of the synthetic stream

In `transaction_stream.py`, replace `TransactionStream.next_batch` with a
tailable-cursor read from your `transactions` collection, e.g.:

```python
def next_batch(self, n):
    return list(
        transactions_col.find().sort("timestamp", -1).limit(n)
    )
```
