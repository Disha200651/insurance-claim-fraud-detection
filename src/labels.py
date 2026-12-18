"""Human-readable labels and one-hot feature parsing helpers."""
from __future__ import annotations

import re
from typing import Any, Mapping

import pandas as pd

from src.config import DOMAIN_FEATURE_COLS

# Clean labels for raw model columns and engineered domain flags.
FEATURE_LABELS: dict[str, str] = {
    "Month": "Incident Month",
    "WeekOfMonth": "Incident Week of Month",
    "DayOfWeek": "Incident Day of Week",
    "Make": "Vehicle Make",
    "AccidentArea": "Accident Area",
    "DayOfWeekClaimed": "Claim Day of Week",
    "MonthClaimed": "Claim Month",
    "WeekOfMonthClaimed": "Claim Week of Month",
    "Sex": "Policyholder Sex",
    "MaritalStatus": "Marital Status",
    "Age": "Driver Age",
    "Fault": "Fault Rating",
    "PolicyType": "Policy Type",
    "VehicleCategory": "Vehicle Category",
    "VehiclePrice": "Vehicle Price Band",
    "PolicyNumber": "Policy Number",
    "RepNumber": "Representative ID",
    "Deductible": "Deductible (INR)",
    "DriverRating": "Driver Rating",
    "Days_Policy_Accident": "Days: Policy to Accident",
    "Days_Policy_Claim": "Days: Policy to Claim",
    "PastNumberOfClaims": "Past Number of Claims",
    "AgeOfVehicle": "Vehicle Age",
    "AgeOfPolicyHolder": "Policyholder Age Band",
    "PoliceReportFiled": "Police Report Filed",
    "WitnessPresent": "Witness Present",
    "AgentType": "Agent Type",
    "NumberOfSuppliments": "Number of Supplements",
    "AddressChange_Claim": "Address Change at Claim",
    "NumberOfCars": "Number of Cars",
    "Year": "Policy Year",
    "BasePolicy": "Base Policy",
    "no_police_or_witness": "No Police Report & No Witness",
    "recent_address_change": "Recent Address Change",
    "repeat_claimant_flag": "Repeat Claimant (2+ Prior Claims)",
    "fraud_risk_score": "Fraud Risk Score",
    "anomaly_index": "Anomaly Index",
    "priority_band": "Priority Band",
    "flagged_for_review": "Flagged for Review",
    "historical_label_actual": "Historical Label (Actual)",
    "claim_id": "Claim ID",
    "claimant_tag": "Claimant / Policyholder Tag",
    "garage_tag": "Repair Garage / Shop",
    "witness_tag": "Witness / Contact",
    "policy_ref": "Policy Reference",
    "incident_date": "Incident Date",
}

COLUMN_LABELS = FEATURE_LABELS

MODEL_LABELS: dict[str, str] = {
    "xgb_pos_weight": "XGBoost · Weighted",
    "xgb_smote": "XGBoost · SMOTE",
    "rf_class_weight": "Random Forest · Weighted",
    "rf_smote": "Random Forest · SMOTE",
    "logreg_class_weight": "Logistic Regression · Weighted",
    "logreg_smote": "Logistic Regression · SMOTE",
    "isolation_forest": "Isolation Forest · Anomaly",
}


def model_label(name: str) -> str:
    """Return a clean display name for a model key."""
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def label_for(column: str) -> str:
    """Return a clean label for a raw or engineered column name."""
    return FEATURE_LABELS.get(column, column.replace("_", " ").title())


def format_inr(amount: Any, decimals: int = 0) -> str:
    """Format an amount in Indian rupees with Indian digit grouping (e.g. ₹12,34,567)."""
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(value):
        return "—"
    negative = value < 0
    formatted = f"{abs(value):.{decimals}f}"
    whole, _, frac = formatted.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups) + "," + tail
    result = f"₹{whole}" + (f".{frac}" if frac else "")
    return f"-{result}" if negative else result


def format_inr_band(value: Any) -> str:
    """Display a VehiclePrice band with INR symbols (e.g. '20000 to 29000' -> '₹20,000 to ₹29,000').

    This is for display only. Raw band strings used as model inputs stay unchanged.
    """
    if value is None:
        return "Missing"
    try:
        if pd.isna(value):
            return "Missing"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return "Missing"
    lower = text.lower()
    number = re.search(r"\d[\d,]*(?:\.\d+)?", lower)
    if not number:
        return text
    if " to " in lower:
        parts = re.split(r"\s+to\s+", lower, maxsplit=1)
        nums = [re.search(r"\d[\d,]*(?:\.\d+)?", part) for part in parts]
        if len(nums) == 2 and nums[0] and nums[1]:
            return f"{format_inr(nums[0].group(0))} to {format_inr(nums[1].group(0))}"
    if lower.startswith("less than"):
        return f"less than {format_inr(number.group(0))}"
    if lower.startswith("more than"):
        return f"more than {format_inr(number.group(0))}"
    if re.fullmatch(r"\d[\d,]*(?:\.\d+)?", lower):
        return format_inr(lower)
    return text


def rename_columns(df: pd.DataFrame, extra: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Return a copy of df with raw column names replaced by clean labels."""
    mapping = {c: label_for(c) for c in df.columns}
    if extra:
        mapping.update({k: v for k, v in extra.items() if k in df.columns})
    return df.rename(columns=mapping)


def strip_transformer_prefix(raw_name: str) -> str:
    """Remove ColumnTransformer prefixes such as num__, ord__, nom__."""
    name = str(raw_name)
    for prefix in ("num__", "ord__", "nom__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    if "__" in name:
        return name.split("__", 1)[1]
    return name


def parse_feature_name(raw_name: str, known_columns: list[str]) -> dict[str, Any]:
    """
    Parse a transformed feature name into its source column and optional
    one-hot category.

    ``nom__Make_Toyota`` -> column ``Make``, category ``Toyota``.
    ``num__Age`` -> column ``Age``, category ``None``.
    """
    name = strip_transformer_prefix(raw_name)
    if name in known_columns:
        return {"raw": str(raw_name), "column": name, "category": None}

    # Longest column prefix first so e.g. Days_Policy_Accident wins over Day.
    for col in sorted(known_columns, key=len, reverse=True):
        if name.startswith(col + "_"):
            return {
                "raw": str(raw_name),
                "column": col,
                "category": name[len(col) + 1:],
            }
    return {"raw": str(raw_name), "column": name, "category": None}


def format_feature_label(column: str, category: str | None = None) -> str:
    """Build a readable chart/table label such as 'Vehicle Make: Toyota'."""
    base = label_for(column)
    if category is None:
        return base
    if column in DOMAIN_FEATURE_COLS:
        return base
    if column == "VehiclePrice":
        category = format_inr_band(category)
    return f"{base}: {category}"


def _same_value(a: Any, b: Any) -> bool:
    """Compare claim value and encoded category with NaN-safe string matching."""
    if pd.isna(a):
        return False
    return str(a).strip().lower() == str(b).strip().lower()


def describe_feature_value(
    parsed: dict[str, Any],
    claim_record: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Resolve the displayed claim value for a transformed feature.

    For one-hot features this returns the actual value of the source column
    and whether the encoded category is active for this claim. It never reads
    a category from another column.
    """
    column = parsed["column"]
    category = parsed["category"]
    actual = claim_record.get(column)

    if category is not None:
        is_active = _same_value(actual, category)
        if pd.isna(actual):
            claim_value = "Missing"
        elif column == "VehiclePrice":
            claim_value = format_inr_band(actual)
        else:
            claim_value = str(actual)
        return {
            "display_feature": format_feature_label(column, category),
            "column": column,
            "category": category,
            "claim_value": claim_value,
            "is_active": "Yes" if is_active else "No",
        }

    if pd.isna(actual):
        claim_value = "Missing"
    elif column == "VehiclePrice":
        claim_value = format_inr_band(actual)
    elif isinstance(actual, float):
        claim_value = f"{actual:.2f}".rstrip("0").rstrip(".")
    else:
        claim_value = str(actual)

    return {
        "display_feature": format_feature_label(column),
        "column": column,
        "category": None,
        "claim_value": claim_value,
        "is_active": "—",
    }
