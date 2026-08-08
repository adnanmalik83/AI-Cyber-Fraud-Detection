
import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/cyber_fraud_events_with_rules.csv"
)

EVALUATION_PATH = Path(
    "models/model_evaluation_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CYBER ATTACK INTELLIGENCE ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    DATA_PATH
)

evaluation = pd.read_csv(
    EVALUATION_PATH
)

print(
    f"\nDataset: {df.shape}"
)

print(
    f"Evaluation records: {evaluation.shape}"
)


# ============================================================
# ALIGN TEST RECORDS
# ============================================================

# Recreate the same train/test split used during training.

from sklearn.model_selection import train_test_split


train_indices, test_indices = train_test_split(

    np.arange(len(df)),

    test_size=0.20,

    random_state=42,

    stratify=df["is_fraud"]
)


test_df = df.iloc[
    test_indices
].copy()


test_df = test_df.reset_index(
    drop=True
)

evaluation = evaluation.reset_index(
    drop=True
)


# ============================================================
# ADD MODEL RESULTS
# ============================================================

test_df[
    "ml_probability"
] = evaluation[
    "random_forest_probability"
]

test_df[
    "ml_prediction"
] = evaluation[
    "random_forest_prediction"
]


# ============================================================
# ATTACK DISTRIBUTION
# ============================================================

attack_distribution = (
    test_df[
        "attack_type"
    ]
    .value_counts()
)


print(
    "\nAttack distribution in test set:"
)

print(
    attack_distribution
)


# ============================================================
# ATTACK DETECTION RATE
# ============================================================

attack_detection = (
    test_df
    .groupby("attack_type")
    .agg(

        events=(
            "attack_type",
            "count"
        ),

        detected=(
            "ml_prediction",
            "sum"
        ),

        avg_probability=(
            "ml_probability",
            "mean"
        )

    )
)


attack_detection[
    "detection_rate"
] = (
    attack_detection["detected"]
    /
    attack_detection["events"]
)


attack_detection[
    "detection_rate_pct"
] = (
    attack_detection["detection_rate"]
    * 100
)


attack_detection = (
    attack_detection
    .sort_values(
        "detection_rate",
        ascending=False
    )
)


print(
    "\n" + "=" * 70
)

print(
    "ATTACK DETECTION PERFORMANCE"
)

print(
    "=" * 70
)

print(
    attack_detection.to_string()
)


# ============================================================
# SAVE ATTACK PERFORMANCE
# ============================================================

attack_detection.to_csv(
    "models/attack_detection_performance.csv"
)


# ============================================================
# DETECTION RATE CHART
# ============================================================

plot_data = (
    attack_detection
    .sort_values(
        "detection_rate_pct"
    )
)


plt.figure(
    figsize=(11, 7)
)

bars = plt.barh(

    plot_data.index,

    plot_data[
        "detection_rate_pct"
    ]
)


plt.xlabel(
    "Detection Rate (%)"
)

plt.ylabel(
    "Attack Type"
)

plt.title(
    "AI Detection Rate by Cyber Attack Type"
)


for bar, value in zip(

    bars,

    plot_data[
        "detection_rate_pct"
    ]

):

    plt.text(

        bar.get_width(),

        bar.get_y()
        +
        bar.get_height() / 2,

        f" {value:.1f}%",

        va="center"

    )


plt.xlim(
    0,
    105
)

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR /
    "attack_detection_rate.png",

    dpi=300

)

plt.close()


# ============================================================
# AVERAGE ML RISK BY ATTACK TYPE
# ============================================================

risk_by_attack = (
    test_df
    .groupby("attack_type")
    ["ml_probability"]
    .mean()
    .sort_values()
)


print(
    "\nAverage ML probability by attack:"
)

print(
    risk_by_attack
)


plt.figure(
    figsize=(11, 7)
)

bars = plt.barh(

    risk_by_attack.index,

    risk_by_attack.values * 100

)


plt.xlabel(
    "Average ML Risk Probability (%)"
)

plt.ylabel(
    "Attack Type"
)

plt.title(
    "Average AI Risk Score by Attack Type"
)


for bar, value in zip(

    bars,

    risk_by_attack.values * 100

):

    plt.text(

        bar.get_width(),

        bar.get_y()
        +
        bar.get_height() / 2,

        f" {value:.1f}%",

        va="center"

    )


plt.xlim(
    0,
    105
)

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR /
    "attack_risk_probability.png",

    dpi=300

)

plt.close()


# ============================================================
# BEHAVIORAL ATTACK PROFILE
# ============================================================

profile = (
    test_df
    .groupby("attack_type")
    .agg(

        events=(
            "attack_type",
            "count"
        ),

        avg_amount=(
            "transaction_amount",
            "mean"
        ),

        avg_failed_attempts=(
            "failed_attempts",
            "mean"
        ),

        avg_requests_per_minute=(
            "requests_per_minute",
            "mean"
        ),

        avg_cards_per_ip=(
            "cards_per_ip",
            "mean"
        ),

        avg_accounts_per_ip=(
            "accounts_per_ip",
            "mean"
        ),

        avg_transaction_velocity=(
            "transaction_velocity",
            "mean"
        ),

        device_change_rate=(
            "device_change",
            "mean"
        ),

        location_change_rate=(
            "location_change",
            "mean"
        )

    )
)


print(
    "\n" + "=" * 70
)

print(
    "BEHAVIORAL ATTACK PROFILE"
)

print(
    "=" * 70
)

print(
    profile.round(2).to_string()
)


profile.to_csv(
    "models/attack_behavior_profile.csv"
)


# ============================================================
# REQUEST VELOCITY VS CARD COUNT
# ============================================================

fraud_df = test_df[
    test_df["attack_type"] != "LEGITIMATE"
]


plt.figure(
    figsize=(10, 8)
)

plt.scatter(

    fraud_df[
        "requests_per_minute"
    ],

    fraud_df[
        "cards_per_ip"
    ],

    alpha=0.25

)


plt.xlabel(
    "Requests per Minute"
)

plt.ylabel(
    "Cards per IP"
)

plt.title(
    "Cyber Attack Behavior: Request Velocity vs Cards per IP"
)

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR /
    "request_velocity_vs_cards_ip.png",

    dpi=300

)

plt.close()


# ============================================================
# FAILED ATTEMPTS VS REQUEST VELOCITY
# ============================================================

plt.figure(
    figsize=(10, 8)
)

plt.scatter(

    fraud_df[
        "failed_attempts"
    ],

    fraud_df[
        "requests_per_minute"
    ],

    alpha=0.25

)


plt.xlabel(
    "Failed Authentication Attempts"
)

plt.ylabel(
    "Requests per Minute"
)

plt.title(
    "Authentication Abuse vs Request Velocity"
)

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR /
    "failed_attempts_vs_request_velocity.png",

    dpi=300

)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "ATTACK ANALYSIS COMPLETE"
)

print(
    "=" * 70
)

print(
    "\nGenerated reports:"
)

print(
    "models/attack_detection_performance.csv"
)

print(
    "models/attack_behavior_profile.csv"
)

print(
    "\nGenerated figures:"
)

print(
    "reports/figures/attack_detection_rate.png"
)

print(
    "reports/figures/attack_risk_probability.png"
)

print(
    "reports/figures/request_velocity_vs_cards_ip.png"
)

print(
    "reports/figures/failed_attempts_vs_request_velocity.png"
)

