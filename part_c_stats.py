
import os
import pandas as pd

# Create the outputs folder
os.makedirs("outputs", exist_ok=True)

# Read the cleaned ticket data
tickets = pd.read_csv("data/clean/tickets.csv")

# Keep only closed tickets
closed = tickets.dropna(subset=["resolution_hours"]).copy()
hours = closed["resolution_hours"].astype(float)

# Calculate descriptive statistics
q1 = hours.quantile(0.25)
q3 = hours.quantile(0.75)
iqr = q3 - q1

descriptives = [
    ("n", len(hours)),
    ("mean", hours.mean()),
    ("median", hours.median()),
    ("std_sample", hours.std(ddof=1)),
    ("std_population", hours.std(ddof=0)),
    ("skew", hours.skew()),
    ("q1", q1),
    ("q3", q3)
]

descriptive_df = pd.DataFrame(
    descriptives,
    columns=["metric", "value"]
)

descriptive_df.to_csv(
    "outputs/descriptives.csv",
    index=False
)

# Calculate outliers using the three IQR rules
outlier_results = []

for multiplier in [1.0, 1.5, 3.0]:

    cutoff = q3 + multiplier * iqr

    outliers = hours[hours > cutoff]

    examples = ", ".join(
        str(x) for x in outliers.head(5).tolist()
    )

    outlier_results.append({
        "metric": "resolution_hours",
        "rule": "IQR_" + str(multiplier),
        "n_outliers": len(outliers),
        "cutoff": cutoff,
        "example_outliers": examples
    })

# Calculate outliers using the z-score rule
mean = hours.mean()
std = hours.std(ddof=0)

z_scores = (hours - mean) / std
z_outliers = hours[z_scores.abs() > 3]

z_examples = ", ".join(
    str(x) for x in z_outliers.head(5).tolist()
)

outlier_results.append({
    "metric": "resolution_hours",
    "rule": "z_score_3",
    "n_outliers": len(z_outliers),
    "cutoff": "mean ± 3 population std",
    "example_outliers": z_examples
})

outlier_df = pd.DataFrame(outlier_results)

outlier_df.to_csv(
    "outputs/outliers.csv",
    index=False
)

print("Part C Task 1 completed.")
print("\nDescriptive statistics:")
print(descriptive_df.to_string(index=False))

print("\nOutlier results:")
print(outlier_df.to_string(index=False))


# Task 4A: 95% confidence intervals for four metro cities

import os
import pandas as pd
from scipy import stats
import numpy as np

# Load clean tickets and keep closed tickets
df = pd.read_csv("data/clean/tickets.csv")
df = df[df["resolution_hours"].notna()].copy()

cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

results = []

for city in cities:
    values = df[df["city"] == city]["resolution_hours"]

    n = len(values)
    mean = values.mean()
    sample_std = values.std()

    critical_value = stats.t.ppf(0.975, df=n - 1)
    margin = critical_value * sample_std / np.sqrt(n)

    results.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - margin,
        "ci_high": mean + margin
    })

os.makedirs("outputs", exist_ok=True)

ci_df = pd.DataFrame(results)
ci_df.to_csv("outputs/confidence_intervals.csv", index=False)

print("\nConfidence intervals:")
print(ci_df)


# Task 4B: Simulated rejection rates

import numpy as np
import pandas as pd
from scipy import stats
import os

# Load closed-ticket resolution times
df = pd.read_csv("data/clean/tickets.csv")
population = df["resolution_hours"].dropna().to_numpy()

population_mean = population.mean()

scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

results = []

for true_mean, sample_size in scenarios:

    # Shift the population to the required true mean
    shifted_population = population + (true_mean - population_mean)

    # Create a fresh random generator for this scenario
    rng = np.random.default_rng(11)

    rejections = 0

    # Run 2,000 simulated studies
    for i in range(2000):

        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)

        t_statistic = (
            sample_mean - 24
        ) / (
            sample_std / np.sqrt(sample_size)
        )

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        if abs(t_statistic) > critical_value:
            rejections += 1

    rejection_rate = rejections / 2000

    results.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })

os.makedirs("outputs", exist_ok=True)

error_df = pd.DataFrame(results)
error_df.to_csv("outputs/error_rates.csv", index=False)

print("\nSimulated rejection rates:")
print(error_df)
