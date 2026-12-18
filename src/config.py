from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "fraud_oracle.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "fraud_audit.db"

# Reproducibility & split ratios
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Target & identifier columns
TARGET_COL = "FraudFound_P"
DROP_COLS = ["PolicyNumber"]
# Operational IDs kept out of fraud modeling to avoid ID leakage.
# RepNumber is inspected only in the separate "Operational / Rep ID Audit".
OPERATIONAL_COLS = ["RepNumber"]
MODEL_DROP_COLS = ["PolicyNumber", "RepNumber"]

# Fairness / false-positive audit columns
FAIRNESS_COLS = ["AgeOfPolicyHolder", "Sex", "MaritalStatus"]

# Ordinal mappings for banded/ordered string columns in fraud_oracle.csv
ORDINAL_MAPPINGS: dict[str, dict[str, int]] = {
    "VehiclePrice": {
        "less than 20000": 1,
        "20000 to 29000": 2,
        "30000 to 39000": 3,
        "40000 to 59000": 4,
        "60000 to 69000": 5,
        "more than 69000": 6,
    },
    "PastNumberOfClaims": {
        "none": 0,
        "1": 1,
        "2 to 4": 2,
        "more than 4": 3,
    },
    "AgeOfVehicle": {
        "new": 0,
        "2 years": 2,
        "3 years": 3,
        "4 years": 4,
        "5 years": 5,
        "6 years": 6,
        "7 years": 7,
        "more than 7": 8,
    },
    "NumberOfSuppliments": {
        "none": 0,
        "1 to 2": 1,
        "3 to 5": 2,
        "more than 5": 3,
    },
    "Days_Policy_Accident": {
        "none": 0,
        "1 to 7": 1,
        "8 to 15": 2,
        "15 to 30": 3,
        "more than 30": 4,
    },
    "Days_Policy_Claim": {
        "none": 0,
        "15 to 30": 1,
        "more than 30": 2,
    },
    "AgeOfPolicyHolder": {
        "16 to 17": 1,
        "18 to 20": 2,
        "21 to 25": 3,
        "26 to 30": 4,
        "31 to 35": 5,
        "36 to 40": 6,
        "41 to 50": 7,
        "51 to 65": 8,
        "over 65": 9,
    },
}

# Nominal categorical columns (one-hot encoded later inside pipeline)
NOMINAL_COLS: list[str] = [
    "Make",
    "AccidentArea",
    "DayOfWeek",
    "Month",
    "WeekOfMonth",
    "DayOfWeekClaimed",
    "MonthClaimed",
    "WeekOfMonthClaimed",
    "Sex",
    "MaritalStatus",
    "Fault",
    "PolicyType",
    "VehicleCategory",
    "PoliceReportFiled",
    "WitnessPresent",
    "AgentType",
    "NumberOfCars",
    "BasePolicy",
]

# Domain-risk flags engineered in src/features.py
DOMAIN_FEATURE_COLS = [
    "no_police_or_witness",
    "recent_address_change",
    "repeat_claimant_flag",
]

# Attributes used for collusion / entity overlap analysis
COLLUSION_ATTRS = [
    "PolicyType",
    "Make",
    "AccidentArea",
    "Days_Policy_Accident",
    "PastNumberOfClaims",
    "AddressChange_Claim",
    "AgeOfPolicyHolder",
]

# Numeric columns (after cleaning Age == 0 and ordinal mapping)
NUMERIC_COLS: list[str] = [
    "Age",
    "PolicyNumber",  # explicitly dropped before modeling
    "RepNumber",
    "Deductible",
    "DriverRating",
    "Year",
]