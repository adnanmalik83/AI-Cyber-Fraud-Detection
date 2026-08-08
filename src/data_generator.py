import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

NUM_EVENTS = 100_000

RANDOM_SEED = 42

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "cyber_fraud_events.csv"
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# Reference data
# ============================================================

COUNTRIES = [
    "Bahrain",
    "United Arab Emirates",
    "Saudi Arabia",
    "Qatar",
    "Kuwait",
    "United Kingdom",
    "United States",
    "Canada",
    "Germany",
    "India",
    "Pakistan",
    "Singapore",
]

TRANSACTION_TYPES = [
    "purchase",
    "online_payment",
    "cash_withdrawal",
    "transfer",
    "card_verification",
]

ATTACK_TYPES = [
    "LEGITIMATE",
    "CARD_FRAUD",
    "CARD_TESTING",
    "ACCOUNT_TAKEOVER",
    "BRUTE_FORCE",
    "BOT_ACTIVITY",
    "IMPOSSIBLE_TRAVEL",
    "PAYMENT_FRAUD",
    "CREDENTIAL_ABUSE",
]


# ============================================================
# Utility functions
# ============================================================

def random_ip():
    """Generate a synthetic IPv4 address."""

    return ".".join(
        str(random.randint(1, 254))
        for _ in range(4)
    )


def random_timestamp(start_date, end_date):
    """Generate a random timestamp."""

    total_seconds = int(
        (end_date - start_date).total_seconds()
    )

    random_seconds = random.randint(0, total_seconds)

    return start_date + timedelta(
        seconds=random_seconds
    )


def generate_id(prefix):
    """Generate a unique synthetic identifier."""

    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def random_amount():
    """Generate a normal transaction amount."""

    return round(
        np.random.lognormal(
            mean=3.8,
            sigma=1.0
        ),
        2
    )


# ============================================================
# Legitimate events
# ============================================================

def generate_legitimate_event(timestamp):
    """
    Generate normal user activity.
    """

    transaction_amount = random_amount()

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": transaction_amount,

        "transaction_type": random.choice(
            TRANSACTION_TYPES[:4]
        ),

        "login_status": "success",

        "failed_attempts": random.randint(0, 2),

        "requests_per_minute": random.randint(
            1,
            20
        ),

        "cards_per_ip": random.randint(
            1,
            2
        ),

        "accounts_per_ip": random.randint(
            1,
            3
        ),

        "device_change": 0,

        "location_change": 0,

        "transaction_velocity": random.randint(
            1,
            5
        ),

        "previous_transaction_amount": round(
            transaction_amount * random.uniform(
                0.7,
                1.3
            ),
            2
        ),

        "attack_type": "LEGITIMATE",

        "is_fraud": 0,
    }


# ============================================================
# Card fraud
# ============================================================

def generate_card_fraud_event(timestamp):
    """
    Generate suspicious high-value card fraud.
    """

    transaction_amount = round(
        np.random.uniform(
            1000,
            10000
        ),
        2
    )

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": transaction_amount,

        "transaction_type": "purchase",

        "login_status": "success",

        "failed_attempts": random.randint(
            0,
            3
        ),

        "requests_per_minute": random.randint(
            5,
            40
        ),

        "cards_per_ip": random.randint(
            1,
            4
        ),

        "accounts_per_ip": random.randint(
            1,
            5
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": random.choice(
            [0, 1]
        ),

        "transaction_velocity": random.randint(
            5,
            20
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                20,
                300
            ),
            2
        ),

        "attack_type": "CARD_FRAUD",

        "is_fraud": 1,
    }


# ============================================================
# Card testing
# ============================================================

def generate_card_testing_event(timestamp):
    """
    Generate card-testing behavior.

    Typical pattern:
    many cards
    many attempts
    small transactions
    high velocity
    """

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": round(
            np.random.uniform(
                0.50,
                10.00
            ),
            2
        ),

        "transaction_type": "card_verification",

        "login_status": "success",

        "failed_attempts": random.randint(
            1,
            5
        ),

        "requests_per_minute": random.randint(
            30,
            150
        ),

        "cards_per_ip": random.randint(
            5,
            30
        ),

        "accounts_per_ip": random.randint(
            3,
            20
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": random.choice(
            [0, 1]
        ),

        "transaction_velocity": random.randint(
            10,
            100
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                0.50,
                10
            ),
            2
        ),

        "attack_type": "CARD_TESTING",

        "is_fraud": 1,
    }


# ============================================================
# Account takeover
# ============================================================

def generate_account_takeover_event(timestamp):
    """
    Simulate account takeover.

    Typical pattern:
    failed login attempts
    new device
    new location
    high-value transaction
    """

    transaction_amount = round(
        np.random.uniform(
            1000,
            8000
        ),
        2
    )

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": transaction_amount,

        "transaction_type": "purchase",

        "login_status": "success",

        "failed_attempts": random.randint(
            4,
            10
        ),

        "requests_per_minute": random.randint(
            10,
            60
        ),

        "cards_per_ip": random.randint(
            1,
            5
        ),

        "accounts_per_ip": random.randint(
            1,
            5
        ),

        "device_change": 1,

        "location_change": 1,

        "transaction_velocity": random.randint(
            5,
            30
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                20,
                300
            ),
            2
        ),

        "attack_type": "ACCOUNT_TAKEOVER",

        "is_fraud": 1,
    }


# ============================================================
# Brute force
# ============================================================

def generate_brute_force_event(timestamp):
    """
    Generate repeated failed login activity.
    """

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": 0.0,

        "transaction_type": "login",

        "login_status": "failed",

        "failed_attempts": random.randint(
            5,
            20
        ),

        "requests_per_minute": random.randint(
            20,
            120
        ),

        "cards_per_ip": random.randint(
            1,
            10
        ),

        "accounts_per_ip": random.randint(
            1,
            20
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": random.choice(
            [0, 1]
        ),

        "transaction_velocity": random.randint(
            0,
            5
        ),

        "previous_transaction_amount": 0.0,

        "attack_type": "BRUTE_FORCE",

        "is_fraud": 1,
    }


# ============================================================
# Bot activity
# ============================================================

def generate_bot_activity_event(timestamp):
    """
    Generate automated high-volume activity.
    """

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(COUNTRIES),

        "transaction_amount": round(
            np.random.uniform(
                1,
                500
            ),
            2
        ),

        "transaction_type": random.choice(
            TRANSACTION_TYPES
        ),

        "login_status": "success",

        "failed_attempts": random.randint(
            0,
            5
        ),

        "requests_per_minute": random.randint(
            100,
            500
        ),

        "cards_per_ip": random.randint(
            5,
            50
        ),

        "accounts_per_ip": random.randint(
            10,
            100
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": 0,

        "transaction_velocity": random.randint(
            50,
            200
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                1,
                500
            ),
            2
        ),

        "attack_type": "BOT_ACTIVITY",

        "is_fraud": 1,
    }


# ============================================================
# Impossible travel
# ============================================================

def generate_impossible_travel_event(timestamp):
    """
    Generate a geographic anomaly.
    """

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(
            COUNTRIES
        ),

        "transaction_amount": round(
            np.random.uniform(
                100,
                5000
            ),
            2
        ),

        "transaction_type": "purchase",

        "login_status": "success",

        "failed_attempts": random.randint(
            0,
            5
        ),

        "requests_per_minute": random.randint(
            5,
            50
        ),

        "cards_per_ip": random.randint(
            1,
            5
        ),

        "accounts_per_ip": random.randint(
            1,
            5
        ),

        "device_change": 1,

        "location_change": 1,

        "transaction_velocity": random.randint(
            3,
            20
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                20,
                500
            ),
            2
        ),

        "attack_type": "IMPOSSIBLE_TRAVEL",

        "is_fraud": 1,
    }


# ============================================================
# Payment fraud
# ============================================================

def generate_payment_fraud_event(timestamp):
    """
    Generate suspicious payment behavior.
    """

    transaction_amount = round(
        np.random.uniform(
            500,
            7000
        ),
        2
    )

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(
            COUNTRIES
        ),

        "transaction_amount": transaction_amount,

        "transaction_type": "online_payment",

        "login_status": "success",

        "failed_attempts": random.randint(
            0,
            5
        ),

        "requests_per_minute": random.randint(
            5,
            60
        ),

        "cards_per_ip": random.randint(
            1,
            10
        ),

        "accounts_per_ip": random.randint(
            1,
            10
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": random.choice(
            [0, 1]
        ),

        "transaction_velocity": random.randint(
            5,
            40
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                10,
                200
            ),
            2
        ),

        "attack_type": "PAYMENT_FRAUD",

        "is_fraud": 1,
    }


# ============================================================
# Credential abuse
# ============================================================

def generate_credential_abuse_event(timestamp):
    """
    Generate credential abuse activity.
    """

    return {
        "event_id": generate_id("EVT"),
        "timestamp": timestamp,

        "user_id": generate_id("USR"),
        "account_id": generate_id("ACC"),
        "card_id": generate_id("CARD"),

        "ip_address": random_ip(),
        "device_id": generate_id("DEV"),

        "country": random.choice(
            COUNTRIES
        ),

        "transaction_amount": round(
            np.random.uniform(
                0,
                1000
            ),
            2
        ),

        "transaction_type": "login",

        "login_status": random.choice(
            ["failed", "success"]
        ),

        "failed_attempts": random.randint(
            3,
            15
        ),

        "requests_per_minute": random.randint(
            20,
            200
        ),

        "cards_per_ip": random.randint(
            1,
            10
        ),

        "accounts_per_ip": random.randint(
            5,
            50
        ),

        "device_change": random.choice(
            [0, 1]
        ),

        "location_change": random.choice(
            [0, 1]
        ),

        "transaction_velocity": random.randint(
            5,
            50
        ),

        "previous_transaction_amount": round(
            np.random.uniform(
                0,
                500
            ),
            2
        ),

        "attack_type": "CREDENTIAL_ABUSE",

        "is_fraud": 1,
    }


# ============================================================
# Main generator
# ============================================================

def generate_dataset(num_events=NUM_EVENTS):

    print("=" * 60)
    print("AI CYBER-FRAUD EVENT GENERATOR")
    print("=" * 60)

    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 8, 1)

    generators = {
        "LEGITIMATE": generate_legitimate_event,
        "CARD_FRAUD": generate_card_fraud_event,
        "CARD_TESTING": generate_card_testing_event,
        "ACCOUNT_TAKEOVER": generate_account_takeover_event,
        "BRUTE_FORCE": generate_brute_force_event,
        "BOT_ACTIVITY": generate_bot_activity_event,
        "IMPOSSIBLE_TRAVEL": generate_impossible_travel_event,
        "PAYMENT_FRAUD": generate_payment_fraud_event,
        "CREDENTIAL_ABUSE": generate_credential_abuse_event,
    }

    # Approximate event distribution
    attack_distribution = {
        "LEGITIMATE": 0.78,
        "CARD_FRAUD": 0.04,
        "CARD_TESTING": 0.03,
        "ACCOUNT_TAKEOVER": 0.03,
        "BRUTE_FORCE": 0.03,
        "BOT_ACTIVITY": 0.025,
        "IMPOSSIBLE_TRAVEL": 0.02,
        "PAYMENT_FRAUD": 0.025,
        "CREDENTIAL_ABUSE": 0.02,
    }

    event_types = list(
        attack_distribution.keys()
    )

    probabilities = list(
        attack_distribution.values()
    )

    rows = []

    for i in range(num_events):

        attack_type = np.random.choice(
            event_types,
            p=probabilities
        )

        timestamp = random_timestamp(
            start_date,
            end_date
        )

        event = generators[
            attack_type
        ](timestamp)

        rows.append(event)

        if (i + 1) % 10000 == 0:
            print(
                f"Generated {i + 1:,} events..."
            )

    df = pd.DataFrame(rows)

    # Sort chronologically
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # Create output directory
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET GENERATED")
    print("=" * 60)

    print(
        f"Total events: {len(df):,}"
    )

    print(
        f"Fraud/threat events: "
        f"{df['is_fraud'].sum():,}"
    )

    print(
        f"Legitimate events: "
        f"{(df['is_fraud'] == 0).sum():,}"
    )

    print("\nAttack distribution:")

    print(
        df["attack_type"]
        .value_counts()
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )

    return df


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    generate_dataset()