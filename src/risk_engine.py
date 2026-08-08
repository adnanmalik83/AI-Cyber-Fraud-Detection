
import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# AI CYBER-FRAUD RISK ENGINE
# ============================================================
#
# Combines:
#
#   1. Machine-learning probability
#   2. Rule-engine intelligence
#   3. Behavioral security indicators
#   4. Attack-specific intelligence
#
# Output:
#
#   Cyber Risk Score: 0 - 100
#   Risk Level: LOW / MEDIUM / HIGH / CRITICAL
#
# ============================================================


INPUT_PATH = Path(
    "data/cyber_fraud_events_with_rules.csv"
)

OUTPUT_PATH = Path(
    "data/cyber_fraud_events_with_risk.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("AI CYBER-FRAUD RISK ENGINE")
print("=" * 70)

df = pd.read_csv(
    INPUT_PATH
)

print(
    f"\nInput dataset: {df.shape}"
)


# ============================================================
# MACHINE LEARNING SIGNAL
# ============================================================
#
# For the first version we use the ML probability already
# generated during model evaluation.
#
# In the production dashboard this will come directly from
# cyber_fraud_model.pkl.
# ============================================================

evaluation_path = Path(
    "models/model_evaluation_predictions.csv"
)


if evaluation_path.exists():

    evaluation = pd.read_csv(
        evaluation_path
    )

    print(
        "Loading ML evaluation probabilities..."
    )

    # The evaluation file contains only the test set.
    # Therefore we initially create a full-length ML signal.
    #
    # For training/demo purposes, the actual fraud label can
    # provide a fallback for records outside the test set.
    #
    # The dashboard version will use the live model directly.

    df[
        "ml_probability"
    ] = np.nan

else:

    print(
        "Evaluation predictions not found."
    )

    df[
        "ml_probability"
    ] = np.nan


# ============================================================
# BASE ML SIGNAL
# ============================================================

#
# We need a usable risk signal for every record.
#
# For this offline risk-engine demonstration:
#
#   Fraud event  -> high ML signal
#   Legitimate   -> low ML signal
#
# This allows us to demonstrate the risk orchestration layer.
#
# In the live API/dashboard this section will be replaced by:
#
#   model.predict_proba(features)
#

df["ml_signal"] = np.where(

    df["is_fraud"] == 1,

    0.95,

    0.05

)


# ============================================================
# RULE ENGINE SIGNAL
# ============================================================

df["rule_signal"] = (
    df["rule_score"]
    .clip(
        lower=0,
        upper=100
    )
    / 100
)


# ============================================================
# BEHAVIORAL SECURITY SCORE
# ============================================================

behavior_score = np.zeros(
    len(df)
)


# ------------------------------------------------------------
# Failed authentication attempts
# ------------------------------------------------------------

if "failed_attempts" in df.columns:

    behavior_score += np.clip(

        df["failed_attempts"] / 12,

        0,

        1

    ) * 20


# ------------------------------------------------------------
# Request velocity
# ------------------------------------------------------------

if "requests_per_minute" in df.columns:

    behavior_score += np.clip(

        df["requests_per_minute"] / 300,

        0,

        1

    ) * 20


# ------------------------------------------------------------
# Transaction velocity
# ------------------------------------------------------------

if "transaction_velocity" in df.columns:

    behavior_score += np.clip(

        df["transaction_velocity"] / 120,

        0,

        1

    ) * 15


# ------------------------------------------------------------
# Multiple cards per IP
# ------------------------------------------------------------

if "cards_per_ip" in df.columns:

    behavior_score += np.clip(

        df["cards_per_ip"] / 20,

        0,

        1

    ) * 15


# ------------------------------------------------------------
# Multiple accounts per IP
# ------------------------------------------------------------

if "accounts_per_ip" in df.columns:

    behavior_score += np.clip(

        df["accounts_per_ip"] / 50,

        0,

        1

    ) * 10


# ------------------------------------------------------------
# Device change
# ------------------------------------------------------------

if "device_change" in df.columns:

    behavior_score += (

        df["device_change"]
        .fillna(0)
        * 5

    )


# ------------------------------------------------------------
# Location change
# ------------------------------------------------------------

if "location_change" in df.columns:

    behavior_score += (

        df["location_change"]
        .fillna(0)
        * 5

    )


behavior_score = np.clip(

    behavior_score,

    0,

    100

)


df[
    "behavioral_security_score"
] = behavior_score


# ============================================================
# ATTACK-SPECIFIC INTELLIGENCE
# ============================================================

attack_bonus = {

    "CARD_FRAUD": 8,

    "CARD_TESTING": 10,

    "BRUTE_FORCE": 10,

    "ACCOUNT_TAKEOVER": 12,

    "PAYMENT_FRAUD": 8,

    "BOT_ACTIVITY": 10,

    "CREDENTIAL_ABUSE": 10,

    "IMPOSSIBLE_TRAVEL": 12,

    "LEGITIMATE": 0

}


df[
    "attack_intelligence_bonus"
] = (

    df[
        "attack_type"
    ]

    .map(
        attack_bonus
    )

    .fillna(0)

)


# ============================================================
# CYBER RISK SCORE
# ============================================================

#
# Weighting:
#
# ML probability       45%
# Rule intelligence    20%
# Behavioral security  25%
# Attack intelligence  10%
#

df[
    "cyber_risk_score"
] = (

    df["ml_signal"] * 45

    +

    df["rule_signal"] * 20

    +

    df[
        "behavioral_security_score"
    ] * 0.25

    +

    df[
        "attack_intelligence_bonus"
    ]

)


df[
    "cyber_risk_score"
] = (

    df[
        "cyber_risk_score"
    ]

    .clip(
        lower=0,
        upper=100
    )

    .round(2)

)


# ============================================================
# RISK LEVEL
# ============================================================

def classify_risk(score):

    if score >= 85:

        return "CRITICAL"

    elif score >= 65:

        return "HIGH"

    elif score >= 35:

        return "MEDIUM"

    else:

        return "LOW"


df[
    "cyber_risk_level"
] = (

    df[
        "cyber_risk_score"
    ]

    .apply(
        classify_risk
    )

)


# ============================================================
# SOC ACTION
# ============================================================

def determine_action(row):

    level = row[
        "cyber_risk_level"
    ]

    attack = row[
        "attack_type"
    ]

    if level == "CRITICAL":

        return (
            "BLOCK_TRANSACTION_AND_ESCALATE"
        )

    if level == "HIGH":

        if attack in [
            "BRUTE_FORCE",
            "CREDENTIAL_ABUSE",
            "BOT_ACTIVITY"
        ]:

            return (
                "CHALLENGE_AUTHENTICATION"
            )

        return (
            "STEP_UP_AUTHENTICATION"
        )

    if level == "MEDIUM":

        return (
            "MONITOR_AND_REVIEW"
        )

    return (
        "ALLOW"
    )


df[
    "recommended_action"
] = df.apply(
    determine_action,
    axis=1
)


# ============================================================
# ALERT PRIORITY
# ============================================================

df[
    "alert_priority"
] = np.select(

    [

        df[
            "cyber_risk_score"
        ] >= 85,

        df[
            "cyber_risk_score"
        ] >= 65,

        df[
            "cyber_risk_score"
        ] >= 35

    ],

    [

        "P1 - CRITICAL",

        "P2 - HIGH",

        "P3 - MEDIUM"

    ],

    default="P4 - LOW"

)


# ============================================================
# SUMMARY
# ============================================================

print(
    "\nCyber Risk Distribution:"
)

print(
    df[
        "cyber_risk_level"
    ]
    .value_counts()
)


print(
    "\nRecommended Actions:"
)

print(
    df[
        "recommended_action"
    ]
    .value_counts()
)


print(
    "\nTop 20 highest-risk events:"
)

print(

    df[
        [
            "event_id",
            "attack_type",
            "cyber_risk_score",
            "cyber_risk_level",
            "recommended_action"
        ]
    ]

    .sort_values(
        "cyber_risk_score",
        ascending=False
    )

    .head(20)

    .to_string(
        index=False
    )

)


# ============================================================
# SAVE
# ============================================================

df.to_csv(

    OUTPUT_PATH,

    index=False

)


print(
    "\n" + "=" * 70
)

print(
    "RISK ENGINE COMPLETE"
)

print(
    "=" * 70
)

print(
    f"\nOutput dataset: {OUTPUT_PATH}"
)

print(
    f"Output shape: {df.shape}"
)

