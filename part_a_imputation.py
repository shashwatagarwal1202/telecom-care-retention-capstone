
import os
import random
import pandas as pd


def main():

    # Read the cleaned subscriber data
    df = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    # Keep subscribers whose original monthly charges
    # were neither missing nor invalid.
    df = df[
        ~df["monthly_charges_inr_imputed"].astype(bool)
    ].copy()

    # Sort by subscriber ID
    df = df.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    # Select 200 rows using the required random seed
    rng = random.Random(7)
    selected = rng.sample(
        range(len(df)),
        200
    )

    # Separate the selected rows from the remaining rows
    test = df.iloc[selected].copy()
    train = df.drop(selected).copy()

    # Actual charges for comparison
    actual = test["monthly_charges_inr"]

    # Method 1: Overall mean
    global_mean = train["monthly_charges_inr"].mean()

    mean_predictions = [
        global_mean
    ] * len(test)

    mean_mae = (
        actual.reset_index(drop=True)
        - pd.Series(mean_predictions)
    ).abs().mean()

    # Method 2: Overall median
    global_median = train["monthly_charges_inr"].median()

    median_predictions = [
        global_median
    ] * len(test)

    median_mae = (
        actual.reset_index(drop=True)
        - pd.Series(median_predictions)
    ).abs().mean()

    # Method 3: Median within the same plan
    plan_medians = (
        train.groupby("plan_id")["monthly_charges_inr"]
        .median()
    )

    plan_predictions = test["plan_id"].map(
        plan_medians
    )

    plan_mae = (
        actual.reset_index(drop=True)
        - plan_predictions.reset_index(drop=True)
    ).abs().mean()

    # Save the results
    results = pd.DataFrame([
        {
            "strategy": "global_mean",
            "mae_inr": round(mean_mae, 2)
        },
        {
            "strategy": "global_median",
            "mae_inr": round(median_mae, 2)
        },
        {
            "strategy": "plan_median",
            "mae_inr": round(plan_mae, 2)
        }
    ])

    os.makedirs("outputs", exist_ok=True)

    results.to_csv(
        "outputs/imputation_experiment.csv",
        index=False
    )

    print(results)
    print("\nImputation experiment completed.")
    print("Report saved to outputs/imputation_experiment.csv")


if __name__ == "__main__":
    main()
