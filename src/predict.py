import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# ============================================================
# AI CYBER-FRAUD REAL-TIME PREDICTOR
# ============================================================

MODEL_PATH = Path(
    "models/cyber_fraud_model.pkl"
)

FEATURE_PATH = Path(
    "models/feature_names.pkl"
)

DATA_PATH = Path(
    "data/cyber_fraud_events_with_rules.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("AI CYBER-FRAUD REAL-TIME DETECTION")
print("=" * 70)

model = joblib.load(
    MODEL_PATH
)

feature_names = joblib.load(
    FEATURE_PATH
)

print(
    f"\nModel loaded: {MODEL_PATH}"
)

print(
    f"Expected features: {len(feature_names)}"
)


# ============================================================
# LOAD ORIGINAL DATA
#
# We use an existing event as a realistic demonstration
# of the prediction pipeline.
# ============================================================

df = pd.read_csv(
    DATA_PATH
)

print(
    f"Dataset loaded: {df.shape}"
)


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(data):

    data = data.copy()

    drop_columns = [

        "event_id",
        "timestamp",
        "user_id",
        "account_id",
        "card_id",
        "ip_address",
        "device_id",

        "country",

        "is_fraud",

        "attack_type",

        "risk_level",

        "cyber_risk_score",
        "behavioral_risk_score",
        "account_takeover_score",
        "authentication_risk",
        "velocity_risk",
        "card_testing_score",
        "account_targeting_score",
        "device_risk",
        "location_risk",
        "transaction_velocity_risk",

        "high_value_transaction",
        "small_transaction",
        "transaction_amount_ratio",

        "rule_alert",
        "rule_alert_type",
        "rule_severity",
        "rule_score",
        "rule_reason"
    ]

    drop_columns = [
        column
        for column in drop_columns
        if column in data.columns
    ]

    data = data.drop(
        columns=drop_columns
    )

    categorical_columns = data.select_dtypes(
        include=["object", "string"]
    ).columns

    if len(categorical_columns) > 0:

        data = pd.get_dummies(
            data,
            columns=categorical_columns,
            drop_first=True
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.fillna(0)

    # --------------------------------------------------------
    # Ensure exactly the same feature columns as training
    # --------------------------------------------------------

    data = data.reindex(
        columns=feature_names,
        fill_value=0
    )

    return data


# ============================================================
# SELECT DEMONSTRATION EVENT
# ============================================================

# Choose a suspicious event rather than relying on is_fraud
# during prediction.

demo_event = df[
    (
        df["requests_per_minute"] > 100
    )
    &
    (
        df["cards_per_ip"] > 10
    )
    &
    (
        df["transaction_velocity"] > 30
    )
].head(1)


if demo_event.empty:

    demo_event = df.iloc[
        [0]
    ]


# Keep the original event for reporting

event = demo_event.iloc[
    0
]


# ============================================================
# PREPARE EVENT FOR MODEL
# ============================================================

X_event = prepare_features(
    demo_event
)


# ============================================================
# MACHINE LEARNING PREDICTION
# ============================================================

fraud_probability = model.predict_proba(
    X_event
)[0][1]


fraud_prediction = int(
    fraud_probability >= 0.50
)


# ============================================================
# BEHAVIORAL SECURITY SCORE
# ============================================================

behavior_score = 0


behavior_score += min(
    float(event.get("failed_attempts", 0)) / 12,
    1
) * 20


behavior_score += min(
    float(event.get("requests_per_minute", 0)) / 300,
    1
) * 20


behavior_score += min(
    float(event.get("transaction_velocity", 0)) / 120,
    1
) * 15


behavior_score += min(
    float(event.get("cards_per_ip", 0)) / 20,
    1
) * 15


behavior_score += min(
    float(event.get("accounts_per_ip", 0)) / 50,
    1
) * 10


behavior_score += (
    float(event.get("device_change", 0))
    * 5
)


behavior_score += (
    float(event.get("location_change", 0))
    * 5
)


behavior_score = min(
    behavior_score,
    100
)


# ============================================================
# RULE SIGNAL
# ============================================================

rule_score = float(
    event.get(
        "rule_score",
        0
    )
)

rule_signal = min(
    max(rule_score, 0),
    100
)


# ============================================================
# ATTACK INTELLIGENCE
# ============================================================

attack_type = str(
    event.get(
        "attack_type",
        "UNKNOWN"
    )
)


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


attack_intelligence = attack_bonus.get(
    attack_type,
    0
)


# ============================================================
# HYBRID CYBER RISK SCORE
# ============================================================

cyber_risk_score = (

    fraud_probability * 45

    +

    (rule_signal / 100) * 20

    +

    behavior_score * 0.25

    +

    attack_intelligence

)


cyber_risk_score = round(
    min(
        cyber_risk_score,
        100
    ),
    2
)


# ============================================================
# RISK CLASSIFICATION
# ============================================================

if cyber_risk_score >= 85:

    risk_level = "CRITICAL"

elif cyber_risk_score >= 65:

    risk_level = "HIGH"

elif cyber_risk_score >= 35:

    risk_level = "MEDIUM"

else:

    risk_level = "LOW"


# ============================================================
# SECURITY ACTION
# ============================================================

if risk_level == "CRITICAL":

    recommended_action = (
        "BLOCK_TRANSACTION_AND_ESCALATE"
    )

elif risk_level == "HIGH":

    if attack_type in [
        "BRUTE_FORCE",
        "CREDENTIAL_ABUSE",
        "BOT_ACTIVITY"
    ]:

        recommended_action = (
            "CHALLENGE_AUTHENTICATION"
        )

    else:

        recommended_action = (
            "STEP_UP_AUTHENTICATION"
        )

elif risk_level == "MEDIUM":

    recommended_action = (
        "MONITOR_AND_REVIEW"
    )

else:

    recommended_action = (
        "ALLOW"
    )


# ============================================================
# SECURITY SIGNALS
# ============================================================

signals = []

if event.get(
    "requests_per_minute",
    0
) > 100:

    signals.append(
        "High request velocity"
    )


if event.get(
    "cards_per_ip",
    0
) > 10:

    signals.append(
        "Multiple cards associated with IP"
    )


if event.get(
    "accounts_per_ip",
    0
) > 10:

    signals.append(
        "Multiple accounts associated with IP"
    )


if event.get(
    "failed_attempts",
    0
) > 5:

    signals.append(
        "Elevated authentication failures"
    )


if event.get(
    "transaction_velocity",
    0
) > 30:

    signals.append(
        "High transaction velocity"
    )


if event.get(
    "device_change",
    0
) == 1:

    signals.append(
        "Device change detected"
    )


if event.get(
    "location_change",
    0
) == 1:

    signals.append(
        "Location change detected"
    )


# ============================================================
# DISPLAY RESULT
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "SECURITY DECISION"
)

print(
    "=" * 70
)

print(
    f"\nEvent ID:"
    f" {event['event_id']}"
)

print(
    f"Attack Pattern:"
    f" {attack_type}"
)

print(
    f"\nML Fraud Probability:"
    f" {fraud_probability * 100:.2f}%"
)

print(
    f"ML Prediction:"
    f" {'FRAUD' if fraud_prediction else 'LEGITIMATE'}"
)

print(
    f"\nBehavioral Security Score:"
    f" {behavior_score:.2f}/100"
)

print(
    f"Rule Score:"
    f" {rule_signal:.2f}/100"
)

print(
    f"\nCyber Risk Score:"
    f" {cyber_risk_score}/100"
)

print(
    f"Risk Level:"
    f" {risk_level}"
)

print(
    f"\nRecommended Action:"
    f" {recommended_action}"
)


print(
    "\nSecurity Signals:"
)

if signals:

    for signal in signals:

        print(
            f"  [!] {signal}"
        )

else:

    print(
        "  No major behavioral indicators."
    )


print(
    "\n" + "=" * 70
)

print(
    "REAL-TIME DETECTION COMPLETE"
)

print(
    "=" * 70
)