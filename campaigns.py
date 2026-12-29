"""Generate synthetic opt-in marketing events and build point-in-time features."""
from __future__ import annotations
from datetime import date, timedelta
from math import exp
import random

CHANNELS = ("email", "webinar", "display")
COLUMNS = ("event_id", "account_id", "round_id", "touch_date", "channel", "prior_visits", "responded_7d")
SCHEMA = ("event_id STRING, account_id STRING, round_id INT, touch_date DATE, "
          "channel STRING, prior_visits INT, responded_7d INT")
FEATURES = ["visits_scaled", "previous_rate", "history_scaled", "email", "webinar", "display"]


def events(accounts=1000, rounds=12, seed=17, inject_errors=True):
    """One contact per account every 14 days. Outcomes mature after seven days."""
    rng = random.Random(seed)
    result = []
    for i in range(accounts):
        interest = rng.gauss(0, 1)
        account = f"acct_{i:05d}"
        for r in range(1, rounds + 1):
            day = date(2025, 1, 6) + timedelta(days=(r - 1) * 14)
            # Slightly different channel mix at the end, for the monitoring exercise.
            weights = (5, 2, 3) if r <= 10 else (4, 3, 3)
            channel = rng.choices(CHANNELS, weights=weights)[0]
            visits = min(10, max(0, round(rng.gauss(2.1 + 1.3 * interest, 1.8))))
            logit = (-2.6 + 0.65 * interest + 0.25 * visits +
                     {"webinar": 0.85, "email": 0.3, "display": -0.15}[channel])
            outcome = int(rng.random() < 1 / (1 + exp(-logit)))
            result.append((f"{account}_{r:02d}", account, r, day, channel, visits, outcome))
    if inject_errors:
        bad = [
            ("bad_id", None, 1, date(2025, 1, 6), "email", 2, 1),
            ("bad_channel", "bad_a", 1, date(2025, 1, 6), "unknown", 1, 0),
            ("bad_count", "bad_b", 1, date(2025, 1, 6), "display", -2, 0),
            ("bad_label", "bad_c", 1, date(2025, 1, 6), "webinar", 1, 3),
        ]
        duplicate = ("duplicate", "bad_d", 1, date(2025, 1, 6), "email", 2, 1)
        result.extend(bad + [duplicate, duplicate])
    return result


def validate(spark, frame):
    """Quarantine all copies of a repeated ID. Do not pick a winner arbitrarily."""
    frame.createOrReplaceTempView("crl_input")
    return spark.sql("""
        WITH checks AS (
          SELECT *, count(*) OVER (PARTITION BY event_id) AS copies,
            count(*) OVER (PARTITION BY account_id, round_id) AS contacts
          FROM crl_input
        )
        SELECT event_id, account_id, round_id, touch_date, channel, prior_visits, responded_7d,
          CASE
            WHEN event_id IS NULL OR trim(event_id) = '' OR account_id IS NULL
              OR trim(account_id) = '' THEN 'missing_id'
            WHEN copies > 1 THEN 'duplicate_id'
            WHEN contacts > 1 THEN 'duplicate_contact'
            WHEN round_id IS NULL OR round_id < 1 OR touch_date IS NULL
              OR datediff(touch_date, DATE '2025-01-06') <> 14 * (round_id - 1)
              THEN 'invalid_date'
            WHEN channel IS NULL OR channel NOT IN ('email','display','webinar') THEN 'bad_channel'
            WHEN prior_visits IS NULL OR prior_visits NOT BETWEEN 0 AND 10 THEN 'bad_visits'
            WHEN responded_7d IS NULL OR responded_7d NOT IN (0,1) THEN 'bad_label'
          END AS failure
        FROM checks
    """)


def features(spark, valid):
    """The current row and future outcomes are excluded from all history windows."""
    valid.createOrReplaceTempView("crl_valid")
    return spark.sql("""
        SELECT event_id, account_id, round_id, touch_date, channel, responded_7d,
          CAST(prior_visits AS DOUBLE) / 10 AS visits_scaled,
          COALESCE(AVG(responded_7d) OVER hist, 0.0D) AS previous_rate,
          COUNT(*) OVER hist / 4.0D AS history_scaled,
          CAST(channel = 'email' AS INT) AS email,
          CAST(channel = 'webinar' AS INT) AS webinar,
          CAST(channel = 'display' AS INT) AS display
        FROM crl_valid
        WINDOW hist AS (PARTITION BY account_id ORDER BY touch_date
                        ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING)
        ORDER BY round_id, account_id
    """)
