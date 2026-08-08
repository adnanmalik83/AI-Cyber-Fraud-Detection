import pandas as pd
import numpy as np


def add_security_features(df):
    """
    Create cybersecurity-focused behavioral features.

    The function transforms raw transaction, authentication,
    device, location and network signals into security features.
    """

    df = df.copy()

    # ========================================================
    # 1. Transaction anomaly
    # ========================================================

    df["transaction_amount_ratio"] = (
        df["transaction_amount"]
        / (df["previous_transaction_amount"] + 1)
    )

    # Cap extreme values to prevent one transaction
    # from dominating the model.
    df["transaction_amount_ratio"] = (
        df["transaction_amount_ratio"]
        .clip(0, 50)
    )

    # ========================================================
    # 2. Authentication risk
    # ========================================================

    df["authentication_risk"] = (
        df["failed_attempts"] / 20
    ).clip(0, 1)

    # ========================================================
    # 3. Request velocity risk
    # ========================================================

    df["velocity_risk"] = (
        df["requests_per_minute"] / 300
    ).clip(0, 1)

    # ========================================================
    # 4. Card testing signal
    # ========================================================

    df["card_testing_score"] = (
        (
            df["cards_per_ip"] / 20
        ).clip(0, 1)
        *
        (
            df["transaction_velocity"] / 50
        ).clip(0, 1)
    )

    # ========================================================
    # 5. Account targeting signal
    # ========================================================

    df["account_targeting_score"] = (
        df["accounts_per_ip"] / 50
    ).clip(0, 1)

    # ========================================================
    # 6. Device risk
    # ========================================================

    df["device_risk"] = df["device_change"]

    # ========================================================
    # 7. Location risk
    # ========================================================

    df["location_risk"] = df["location_change"]

    # ========================================================
    # 8. Transaction velocity risk
    # ========================================================

    df["transaction_velocity_risk"] = (
        df["transaction_velocity"] / 100
    ).clip(0, 1)

    # ========================================================
    # 9. High-value transaction signal
    # ========================================================

    df["high_value_transaction"] = (
        df["transaction_amount"] >= 1000
    ).astype(int)

    # ========================================================
    # 10. Small transaction testing signal
    # ========================================================

    df["small_transaction"] = (
        df["transaction_amount"] <= 10
    ).astype(int)

    # ========================================================
    # 11. Multi-signal account takeover indicator
    # ========================================================

    df["account_takeover_score"] = (
        (
            df["authentication_risk"] * 0.35
        )
        +
        (
            df["device_risk"] * 0.25
        )
        +
        (
            df["location_risk"] * 0.25
        )
        +
        (
            df["high_value_transaction"] * 0.15
        )
    ).clip(0, 1)

    # ========================================================
    # 12. Behavioral risk score
    # ========================================================

    df["behavioral_risk_score"] = (
        (
            df["authentication_risk"] * 0.20
        )
        +
        (
            df["velocity_risk"] * 0.20
        )
        +
        (
            df["card_testing_score"] * 0.15
        )
        +
        (
            df["account_targeting_score"] * 0.10
        )
        +
        (
            df["device_risk"] * 0.10
        )
        +
        (
            df["location_risk"] * 0.10
        )
        +
        (
            df["transaction_velocity_risk"] * 0.05
        )
        +
        (
            df["high_value_transaction"] * 0.10
        )
    ).clip(0, 1)

    # ========================================================
    # 13. Convert behavioral risk to 0–100
    # ========================================================

    df["cyber_risk_score"] = (
        df["behavioral_risk_score"] * 100
    ).round(2)

    # ========================================================
    # 14. Risk category
    # ========================================================

    df["risk_level"] = pd.cut(
        df["cyber_risk_score"],
        bins=[
            -1,
            25,
            50,
            75,
            100
        ],
        labels=[
            "LOW",
            "MEDIUM",
            "HIGH",
            "CRITICAL"
        ]
    )

    return df


if __name__ == "__main__":

    input_file = "data/cyber_fraud_events.csv"

    output_file = (
        "data/cyber_fraud_events_engineered.csv"
    )

    df = pd.read_csv(input_file)

    print(
        f"Original dataset shape: {df.shape}"
    )

    df = add_security_features(df)

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Engineered dataset shape: {df.shape}"
    )

    print("\nNew security features:")

    new_features = [
        "transaction_amount_ratio",
        "authentication_risk",
        "velocity_risk",
        "card_testing_score",
        "account_targeting_score",
        "device_risk",
        "location_risk",
        "transaction_velocity_risk",
        "high_value_transaction",
        "small_transaction",
        "account_takeover_score",
        "behavioral_risk_score",
        "cyber_risk_score",
        "risk_level"
    ]

    print(
        new_features
    )

    print("\nRisk distribution:")

    print(
        df["risk_level"].value_counts()
    )