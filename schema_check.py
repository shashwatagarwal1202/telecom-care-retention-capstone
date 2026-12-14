
import os
import pandas as pd


SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = str(record.get(field, "")).strip()

        # Check required values.
        if value.lower() in ("", "na", "null", "none"):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        # Check data type.
        if rules["type"] == "int":
            converted_value = safe_int(value)

        elif rules["type"] == "float":
            converted_value = safe_float(value)

        else:
            converted_value = value

        if converted_value is None:
            violations.append((field, "type"))
            continue

        # Check minimum.
        if "min" in rules and converted_value < rules["min"]:
            violations.append((field, "min"))

        # Check maximum.
        if "max" in rules and converted_value > rules["max"]:
            violations.append((field, "max"))

        # Check allowed values.
        if "allowed" in rules and converted_value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def validate_stage(df, stage, report_rows):
    total_violations = 0

    for _, record in df.iterrows():
        violations = validate_record(record, SCHEMA)

        if violations:
            total_violations += 1

        for field, rule in violations:
            report_rows.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": 1
            })

    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": total_violations
    })


def main():
    report_rows = []

    # Validate original subscriber records.
    raw_df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    validate_stage(raw_df, "raw", report_rows)

    # Validate cleaned records when they are available.
    clean_path = "data/clean/subscribers.csv"

    if os.path.exists(clean_path):
        clean_df = pd.read_csv(
            clean_path,
            dtype=str,
            keep_default_na=False
        )

        validate_stage(clean_df, "clean", report_rows)

    # Combine repeated field-rule violations.
    report = pd.DataFrame(report_rows)

    report = (
        report.groupby(
            ["stage", "field", "rule"],
            as_index=False,
            sort=False
        )["violations"]
        .sum()
    )

    os.makedirs("outputs", exist_ok=True)

    report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print("Schema validation completed.")
    print(report.to_string(index=False))
    print("Report saved to outputs/validation_report.csv")


if __name__ == "__main__":
    main()
