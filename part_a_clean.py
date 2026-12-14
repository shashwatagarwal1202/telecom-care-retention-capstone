
import os
import json
import hashlib
import time
import random
import re
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


# --------------------------------------------------
# TASK 3: AUDIT RAW SUBSCRIBER DATA
# --------------------------------------------------

def is_missing(series):
    values = series.astype(str).str.strip()
    return values.isin(["", "NA", "null", "None"])


def audit_subscribers():
    df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(plans["plan_id"])

    checks = []

    def add(name, value):
        checks.append({"check": name, "value": int(value)})

    add("rows", len(df))
    add("exact_duplicate_rows", df.duplicated().sum())

    without_exact = df.drop_duplicates()

    add(
        "key_duplicate_rows_after_exact",
        without_exact["subscriber_id"].duplicated().sum()
    )

    add("missing_tenure_months", is_missing(df["tenure_months"]).sum())
    add("missing_monthly_charges_inr", is_missing(df["monthly_charges_inr"]).sum())
    add("missing_support_calls_30d", is_missing(df["support_calls_30d"]).sum())
    add("missing_plan_id", is_missing(df["plan_id"]).sum())

    add("contract_distinct_raw", df["contract"].nunique())
    add("city_distinct_raw", df["city"].nunique())

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    add(
        "tenure_out_of_range",
        (tenure.notna() & ~tenure.between(1, 72)).sum()
    )

    add(
        "monthly_charges_non_positive",
        (charges.notna() & (charges <= 0)).sum()
    )

    valid_billing = (
        tenure.between(1, 72)
        & (charges > 0)
        & billed.notna()
    )

    mismatch = valid_billing & (
        (billed - tenure * charges).abs() > 0
    )

    add("billing_total_mismatch", mismatch.sum())

    dates = pd.to_datetime(df["signup_date"], errors="coerce")
    add(
        "unparseable_signup_date",
        dates.isna().sum()
    )

    non_missing_plan = ~is_missing(df["plan_id"])
    unknown_plan = non_missing_plan & ~df["plan_id"].isin(valid_plans)

    add("unknown_plan_id", unknown_plan.sum())

    os.makedirs("outputs", exist_ok=True)

    pd.DataFrame(checks).to_csv(
        "outputs/audit_report.csv",
        index=False
    )

    print("Subscriber audit completed.")


# --------------------------------------------------
# COMMON HELPERS
# --------------------------------------------------

def read_raw(path):
    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    # Trim every column and collapse repeated inner spaces.
    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    return df


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            digest.update(block)

    return digest.hexdigest()


# --------------------------------------------------
# TASK 5: CLEAN SUBSCRIBERS
# --------------------------------------------------

def clean_subscribers():
    df = read_raw("data/raw_subscribers.csv")

    # Remember original file order for duplicate handling.
    df["_file_order"] = range(len(df))

    # Convert placeholders into missing values.
    # Empty cancellation_reason is legitimate and stays empty.
    for column in df.columns:
        if column == "cancellation_reason":
            df[column] = df[column].replace(
                {"NA": pd.NA, "null": pd.NA, "None": pd.NA}
            )
        else:
            df[column] = df[column].replace(
                {"": pd.NA, "NA": pd.NA, "null": pd.NA, "None": pd.NA}
            )

    # Standardise text fields.
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
    )

    df["contract"] = df["contract"].replace(
        {"mnth-to-month": "month-to-month"}
    )

    df["city"] = df["city"].str.title()

    # Drop exact duplicates, keeping the first.
    before = len(df)

    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != "_file_order"],
        keep="first"
    )

    exact_duplicates_dropped = before - len(df)

    # Keep the latest record for each subscriber.
    # On a tie, the later row in the original file is kept.
    before = len(df)

    df = df.sort_values(
        ["last_updated", "_file_order"],
        kind="stable"
    )

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    stale_key_duplicates_dropped = before - len(df)

    # Reject missing and unknown plan IDs.
    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(plans["plan_id"].str.strip())

    rejected = []

    for _, row in df.iterrows():
        plan_id = row["plan_id"]

        if pd.isna(plan_id):
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id"
            })

        elif plan_id not in valid_plans:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id"
            })

    rejected_subscribers = len(rejected)

    df = df[
        df["plan_id"].notna()
        & df["plan_id"].isin(valid_plans)
    ].copy()

    # Convert numeric columns.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid tenure and charges become missing.
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = pd.NA

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = pd.NA

    # Record which values need imputation.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    imputed_tenure = int(df["tenure_months_imputed"].sum())
    imputed_charges = int(df["monthly_charges_inr_imputed"].sum())
    imputed_calls = int(df["support_calls_30d_imputed"].sum())

    # Impute tenure and support calls with their overall medians.
    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)

    # Impute monthly charges with the median for the same plan.
    plan_medians = (
        df.groupby("plan_id")["monthly_charges_inr"]
        .transform("median")
    )

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # Required integer columns.
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)
    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    df["churned"] = df["churned"].astype(int)

    # Parse signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df["signup_date"] = df["signup_date"].fillna("")

    signup_date_invalid_flagged = int(
        df["signup_date_invalid"].sum()
    )

    # Flag billing mismatches only when neither input was imputed.
    billing_valid = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & df["total_billed_inr"].notna()
    )

    df["billing_mismatch"] = False

    df.loc[billing_valid, "billing_mismatch"] = (
        df.loc[billing_valid, "total_billed_inr"]
        != (
            df.loc[billing_valid, "tenure_months"]
            * df.loc[billing_valid, "monthly_charges_inr"]
        )
    )

    billing_mismatch_flagged = int(
        df["billing_mismatch"].sum()
    )

    # Exact output column order required by the assignment.
    columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df = df[columns]

    os.makedirs("data/clean", exist_ok=True)

    df.to_csv(
        "data/clean/subscribers.csv",
        index=False
    )

    return {
        "data": df,
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": imputed_tenure,
        "imputed_monthly_charges_inr": imputed_charges,
        "imputed_support_calls_30d": imputed_calls,
        "billing_mismatch_flagged": billing_mismatch_flagged,
        "signup_date_invalid_flagged": signup_date_invalid_flagged,
        "rejected": rejected
    }


# --------------------------------------------------
# TASK 5: CLEAN TICKETS AND MONTHLY USAGE
# --------------------------------------------------

def clean_other_sources(clean_ids, rejected):
    # Fetch tickets using the Task 2 ingestion function.
    api = MockTicketAPI()

    tickets, _ = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    ticket_df = pd.DataFrame(tickets)

    # Reject tickets whose subscriber is not in the clean table.
    rejected_tickets = 0

    for _, row in ticket_df.iterrows():
        if row["subscriber_id"] not in clean_ids:
            rejected.append({
                "entity": "ticket",
                "record_id": row["ticket_id"],
                "reason": "orphan_subscriber"
            })
            rejected_tickets += 1

    ticket_df = ticket_df[
        ticket_df["subscriber_id"].isin(clean_ids)
    ].copy()

    # Parse ticket creation dates.
    ticket_df["created_at"] = pd.to_datetime(
        ticket_df["created_at"],
        errors="coerce"
    )

    ticket_df["created_at"] = (
        ticket_df["created_at"]
        .dt.strftime("%Y-%m-%dT%H:%M:%S")
    )

    # Keep the same columns and order as ticket_store.json.
    ticket_columns = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text"
    ]

    ticket_df = ticket_df[ticket_columns]
    ticket_df = ticket_df.sort_values("ticket_id").reset_index(drop=True)

    ticket_df.to_csv(
        "data/clean/tickets.csv",
        index=False
    )

    # Clean monthly usage by removing orphan subscribers.
    usage_df = read_raw("data/monthly_usage.csv")

    rejected_usage_rows = 0

    for _, row in usage_df.iterrows():
        if row["subscriber_id"] not in clean_ids:
            rejected.append({
                "entity": "monthly_usage",
                "record_id": row["subscriber_id"] + "|" + row["month"],
                "reason": "orphan_subscriber"
            })
            rejected_usage_rows += 1

    usage_df = usage_df[
        usage_df["subscriber_id"].isin(clean_ids)
    ].copy()

    usage_df = usage_df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    usage_df.to_csv(
        "data/clean/monthly_usage.csv",
        index=False
    )

    return {
        "tickets_out": len(ticket_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": rejected_tickets,
        "rejected_usage_rows": rejected_usage_rows
    }


# --------------------------------------------------
# TASK 5: ONE COMPLETE CLEANING RUN
# --------------------------------------------------

def run_cleaning():
    result = clean_subscribers()

    rejected = result["rejected"]

    clean_ids = set(
        result["data"]["subscriber_id"].astype(str)
    )

    other = clean_other_sources(clean_ids, rejected)

    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    ).to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    return {
        "exact_duplicates_dropped": result["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": result["stale_key_duplicates_dropped"],
        "rejected_subscribers": result["rejected_subscribers"],
        "imputed_tenure_months": result["imputed_tenure_months"],
        "imputed_monthly_charges_inr": result["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": result["imputed_support_calls_30d"],
        "billing_mismatch_flagged": result["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": result["signup_date_invalid_flagged"],
        "subscribers_out": len(result["data"]),
        **other
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    audit_subscribers()

    print("Starting cleaning run 1...")
    counts = run_cleaning()

    hash_run1 = sha256_file(
        "data/clean/subscribers.csv"
    )

    print("Starting cleaning run 2...")
    run_cleaning()

    hash_run2 = sha256_file(
        "data/clean/subscribers.csv"
    )

    clean_log = {
        **counts,
        "sha256_run1": hash_run1,
        "sha256_run2": hash_run2
    }

    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(clean_log, file, indent=4)

    print("Cleaning completed.")
    print("Subscriber rows:", counts["subscribers_out"])
    print("Ticket rows:", counts["tickets_out"])
    print("Monthly usage rows:", counts["usage_rows_out"])
    print("SHA-256 hashes equal:", hash_run1 == hash_run2)
    print("Clean log saved to outputs/clean_log.json")


if __name__ == "__main__":
    main()
