
import json
import os
import numpy as np
import pandas as pd

os.makedirs("outputs", exist_ok=True)

# Read cleaned ticket data
tickets = pd.read_csv("data/clean/tickets.csv")

# Keep only closed tickets
df = tickets.dropna(subset=["resolution_hours"]).copy()

# Population statistics
population_mean = df["resolution_hours"].mean()
population_std = df["resolution_hours"].std(ddof=0)

# Population city proportions
population_city = df["city"].value_counts(normalize=True)

# Function to calculate city total variation distance
def city_tvd(sample):
    sample_city = sample["city"].value_counts(normalize=True)

    sample_city, population = sample_city.align(
        population_city,
        fill_value=0
    )

    return 0.5 * (sample_city - population).abs().sum()


# Function to calculate sampling results
def sampling_result(sample, method):
    return {
        "method": method,
        "n": len(sample),
        "mean_error": abs(
            sample["resolution_hours"].mean() - population_mean
        ),
        "city_tvd": city_tvd(sample)
    }



# 1. Simple random sample
srs = df.reset_index(drop=True).sample(
    n=400,
    random_state=400
)

# 2. Stratified sample by city
stratified_parts = []

for city, group in df.groupby("city"):
    city_sample = group.sample(
        frac=400 / len(df),
        random_state=400
    )
    stratified_parts.append(city_sample)

stratified = pd.concat(stratified_parts)

# 3. Convenience sample: first 400 rows after sorting by city
convenience = df.sort_values(
    "city"
).head(400)


# Save sampling results
results = [
    sampling_result(srs, "srs"),
    sampling_result(stratified, "stratified"),
    sampling_result(convenience, "convenience")
]

sampling_df = pd.DataFrame(results)

sampling_df.to_csv(
    "outputs/sampling.csv",
    index=False
)


# Central Limit Theorem experiment
rng = np.random.default_rng(42)

sample_means = []

for _ in range(500):
    sample = rng.choice(
        df["resolution_hours"].to_numpy(),
        size=50,
        replace=True
    )

    sample_means.append(sample.mean())

sample_means = np.array(sample_means)

empirical_sd = sample_means.std(ddof=1)
theoretical_se = population_std / np.sqrt(50)

clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(
        pd.Series(sample_means).skew()
    )
}

with open("outputs/clt.json", "w") as f:
    json.dump(clt_results, f, indent=4)


# Display results
print("Part C Task 2 completed.")

print("\nSampling results:")
print(sampling_df.to_string(index=False))

print("\nCentral Limit Theorem results:")
print(json.dumps(clt_results, indent=4))
