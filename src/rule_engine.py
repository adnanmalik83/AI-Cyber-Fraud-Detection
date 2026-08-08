import pandas as pd
import numpy as np


def apply_rule_engine(df):
    """
    Apply deterministic cybersecurity detection rules.

    The rule engine is designed to complement machine learning.
    Rules are particularly useful for high-confidence security
    conditions such as brute force, card testing and account takeover.
    """

    df = df.copy()

    # ---------------------------------------------------------
    # Default values
    # ---------------------------------------------------------

    df["rule_alert"] = 0
    df["rule_alert_type"] = "NONE"
    df["rule_severity"] = "NONE"
    df["rule_score"] = 0
    df["rule_reason"] = ""

    # ---------------------------------------------------------
    # Rule 1 — Brute Force
    # ---------------------------------------------------------

    brute_force = (
        (df["failed_attempts"] >= 5)
        &
        (df["requests_per_minute"] >= 20)
    )

    df.loc[brute_force, "rule_alert"] = 1

    df.loc[
        brute_force,
        "rule_alert_type"
    ] = "BRUTE_FORCE"

    df.loc[
        brute_force,
        "rule_severity"
    ] = "HIGH"

    df.loc[
        brute_force,
        "rule_score"
    ] = 85

    df.loc[
        brute_force,
        "rule_reason"
    ] = (
        "Multiple failed authentication attempts "
        "combined with elevated request velocity"
    )

    # ---------------------------------------------------------
    # Rule 2 — Card Testing
    # ---------------------------------------------------------

    card_testing = (
        (df["cards_per_ip"] >= 5)
        &
        (df["transaction_velocity"] >= 10)
        &
        (df["transaction_amount"] <= 10)
    )

    df.loc[card_testing, "rule_alert"] = 1

    df.loc[
        card_testing,
        "rule_alert_type"
    ] = "CARD_TESTING"

    df.loc[
        card_testing,
        "rule_severity"
    ] = "CRITICAL"

    df.loc[
        card_testing,
        "rule_score"
    ] = 95

    df.loc[
        card_testing,
        "rule_reason"
    ] = (
        "Multiple cards associated with the same IP "
        "combined with high transaction velocity "
        "and low-value authorization attempts"
    )

    # ---------------------------------------------------------
    # Rule 3 — Account Takeover
    # ---------------------------------------------------------

    account_takeover = (
        (df["failed_attempts"] >= 4)
        &
        (df["device_change"] == 1)
        &
        (df["location_change"] == 1)
        &
        (df["transaction_amount"] >= 1000)
    )

    df.loc[account_takeover, "rule_alert"] = 1

    df.loc[
        account_takeover,
        "rule_alert_type"
    ] = "ACCOUNT_TAKEOVER"

    df.loc[
        account_takeover,
        "rule_severity"
    ] = "CRITICAL"

    df.loc[
        account_takeover,
        "rule_score"
    ] = 98

    df.loc[
        account_takeover,
        "rule_reason"
    ] = (
        "Failed authentication attempts followed by "
        "device and location changes with a high-value transaction"
    )

    # ---------------------------------------------------------
    # Rule 4 — Bot Activity
    # ---------------------------------------------------------

    bot_activity = (
        (df["requests_per_minute"] >= 100)
        &
        (df["accounts_per_ip"] >= 10)
    )

    df.loc[bot_activity, "rule_alert"] = 1

    df.loc[
        bot_activity,
        "rule_alert_type"
    ] = "BOT_ACTIVITY"

    df.loc[
        bot_activity,
        "rule_severity"
    ] = "HIGH"

    df.loc[
        bot_activity,
        "rule_score"
    ] = 90

    df.loc[
        bot_activity,
        "rule_reason"
    ] = (
        "Abnormally high request velocity targeting "
        "multiple accounts from the same IP"
    )

    # ---------------------------------------------------------
    # Rule 5 — Credential Abuse
    # ---------------------------------------------------------

    credential_abuse = (
        (df["failed_attempts"] >= 3)
        &
        (df["accounts_per_ip"] >= 5)
        &
        (df["requests_per_minute"] >= 20)
    )

    df.loc[credential_abuse, "rule_alert"] = 1

    df.loc[
        credential_abuse,
        "rule_alert_type"
    ] = "CREDENTIAL_ABUSE"

    df.loc[
        credential_abuse,
        "rule_severity"
    ] = "HIGH"

    df.loc[
        credential_abuse,
        "rule_score"
    ] = 88

    df.loc[
        credential_abuse,
        "rule_reason"
    ] = (
        "Repeated authentication failures targeting "
        "multiple accounts from a common IP"
    )

    # ---------------------------------------------------------
    # Rule 6 — Impossible Travel
    # ---------------------------------------------------------

    impossible_travel = (
        (df["location_change"] == 1)
        &
        (df["device_change"] == 1)
        &
        (df["transaction_amount"] >= 500)
    )

    df.loc[impossible_travel, "rule_alert"] = 1

    df.loc[
        impossible_travel,
        "rule_alert_type"
    ] = "IMPOSSIBLE_TRAVEL"

    df.loc[
        impossible_travel,
        "rule_severity"
    ] = "HIGH"

    df.loc[
        impossible_travel,
        "rule_score"
    ] = 82

    df.loc[
        impossible_travel,
        "rule_reason"
    ] = (
        "New device and geographic location associated "
        "with a significant transaction"
    )

    # ---------------------------------------------------------
    # Rule 7 — High Value Transaction
    # ---------------------------------------------------------

    high_value = (
        (df["transaction_amount"] >= 5000)
        &
        (df["transaction_velocity"] >= 5)
    )

    df.loc[high_value, "rule_alert"] = 1

    df.loc[
        high_value,
        "rule_alert_type"
    ] = "HIGH_VALUE_TRANSACTION"

    df.loc[
        high_value,
        "rule_severity"
    ] = "MEDIUM"

    df.loc[
        high_value,
        "rule_score"
    ] = 70

    df.loc[
        high_value,
        "rule_reason"
    ] = (
        "High-value transaction combined with elevated "
        "transaction velocity"
    )

    # ---------------------------------------------------------
    # Rule 8 — High Risk IP Behavior
    # ---------------------------------------------------------

    high_risk_ip = (
        (df["accounts_per_ip"] >= 20)
        &
        (df["requests_per_minute"] >= 50)
    )

    df.loc[high_risk_ip, "rule_alert"] = 1

    df.loc[
        high_risk_ip,
        "rule_alert_type"
    ] = "SUSPICIOUS_IP_ACTIVITY"

    df.loc[
        high_risk_ip,
        "rule_severity"
    ] = "HIGH"

    df.loc[
        high_risk_ip,
        "rule_score"
    ] = 87

    df.loc[
        high_risk_ip,
        "rule_reason"
    ] = (
        "IP address demonstrates unusually high "
        "account targeting and request volume"
    )

    return df


# =============================================================
# Main
# =============================================================

if __name__ == "__main__":

    input_file = (
        "data/cyber_fraud_events_engineered.csv"
    )

    output_file = (
        "data/cyber_fraud_events_with_rules.csv"
    )

    print("=" * 60)
    print("AI CYBER-FRAUD RULE ENGINE")
    print("=" * 60)

    df = pd.read_csv(input_file)

    print(
        f"\nInput dataset: {df.shape}"
    )

    df = apply_rule_engine(df)

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Output dataset: {df.shape}"
    )

    print("\nRule alerts:")

    print(
        df["rule_alert"]
        .value_counts()
    )

    print("\nAlert types:")

    print(
        df.loc[
            df["rule_alert"] == 1,
            "rule_alert_type"
        ].value_counts()
    )

    print("\nSeverity distribution:")

    print(
        df.loc[
            df["rule_alert"] == 1,
            "rule_severity"
        ].value_counts()
    )

    print(
        f"\nSaved to:\n{output_file}"
    )