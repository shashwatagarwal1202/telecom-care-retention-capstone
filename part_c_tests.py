import pandas as pd
import numpy as np
from scipy import stats

# Load cleaned ticket data
df = pd.read_csv("data/clean/tickets.csv")

# Keep only closed tickets
df = df[df["resolution_hours"].notna()].copy()

# Convert ticket creation date into datetime
df["created_at"] = pd.to_datetime(df["created_at"])

# Prepare weekday and weekend ticket groups
df["day_of_week"] = df["created_at"].dt.day_of_week

weekday = df[df["day_of_week"] < 5]["resolution_hours"]
weekend = df[df["day_of_week"] >= 5]["resolution_hours"]

# T1: One-sample t-test
sample_mean = df["resolution_hours"].mean()
sample_std = df["resolution_hours"].std()
n = len(df)

t1_statistic = (sample_mean - 24) / (sample_std / np.sqrt(n))

t1_p_value = 2 * stats.t.sf(abs(t1_statistic), df=n - 1)

if t1_p_value < 0.05:
    t1_decision = "reject_H0"
else:
    t1_decision = "fail_to_reject_H0"

print("\nT1: One-sample t-test")
print("Statistic:", t1_statistic)
print("Degrees of freedom:", n - 1)
print("P-value:", t1_p_value)
print("Decision:", t1_decision)

# T2: Two-sample t-test (weekday vs weekend)

weekday_mean = weekday.mean()
weekend_mean = weekend.mean()

weekday_var = weekday.var()
weekend_var = weekend.var()

n1 = len(weekday)
n2 = len(weekend)

t2_statistic = (weekday_mean - weekend_mean) / np.sqrt(
    weekday_var / n1 + weekend_var / n2
)

t2_df = n1 + n2 - 2

t2_p_value = 2 * stats.t.sf(abs(t2_statistic), df=t2_df)

if t2_p_value < 0.05:
    t2_decision = "reject_H0"
else:
    t2_decision = "fail_to_reject_H0"

print("\nT2: Weekday vs weekend")
print("Statistic:", t2_statistic)
print("Degrees of freedom:", t2_df)
print("P-value:", t2_p_value)
print("Decision:", t2_decision)

# T3: Paired t-test (30 agents)

agents = pd.read_csv("data/agents.csv")

differences = agents["hours_before"] - agents["hours_after"]

n3 = len(differences)
mean_diff = differences.mean()
std_diff = differences.std()

t3_statistic = mean_diff / (std_diff / np.sqrt(n3))

t3_df = n3 - 1

t3_p_value = 2 * stats.t.sf(abs(t3_statistic), df=t3_df)

if t3_p_value < 0.05:
    t3_decision = "reject_H0"
else:
    t3_decision = "fail_to_reject_H0"

print("\nT3: Paired t-test")
print("Number of agents:", n3)
print("Statistic:", t3_statistic)
print("Degrees of freedom:", t3_df)
print("P-value:", t3_p_value)
print("Decision:", t3_decision)

# T4: One-way ANOVA across four cities

cities = ["Delhi", "Bengaluru", "Hyderabad", "Mumbai"]

city_groups = [
    df[df["city"] == city]["resolution_hours"]
    for city in cities
]

f_statistic, t4_p_value = stats.f_oneway(*city_groups)

t4_df = len(cities) - 1

if t4_p_value < 0.05:
    t4_decision = "reject_H0"
else:
    t4_decision = "fail_to_reject_H0"

print("\nT4: One-way ANOVA")
print("F-statistic:", f_statistic)
print("Degrees of freedom:", t4_df)
print("P-value:", t4_p_value)
print("Decision:", t4_decision)

# T5: Chi-square test of independence

city_tickets = df[df["city"].isin(cities)]

contingency_table = pd.crosstab(
    city_tickets["city"],
    city_tickets["channel"]
)

chi2_statistic, t5_p_value, t5_df, expected = stats.chi2_contingency(
    contingency_table
)

if t5_p_value < 0.05:
    t5_decision = "reject_H0"
else:
    t5_decision = "fail_to_reject_H0"

print("\nT5: Chi-square test of independence")
print("Chi-square statistic:", chi2_statistic)
print("Degrees of freedom:", t5_df)
print("P-value:", t5_p_value)
print("Decision:", t5_decision)

# Save all five hypothesis test results

results = [
    {
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution time equals 24 hours",
        "statistic": t1_statistic,
        "df": n - 1,
        "p_value": t1_p_value,
        "decision": t1_decision
    },
    {
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution time",
        "statistic": t2_statistic,
        "df": t2_df,
        "p_value": t2_p_value,
        "decision": t2_decision
    },
    {
        "test_id": "T3",
        "description": "Paired t-test: agent hours before vs after",
        "statistic": t3_statistic,
        "df": t3_df,
        "p_value": t3_p_value,
        "decision": t3_decision
    },
    {
        "test_id": "T4",
        "description": "One-way ANOVA: resolution time across four cities",
        "statistic": f_statistic,
        "df": "3,3488",
        "p_value": t4_p_value,
        "decision": t4_decision
    },
    {
        "test_id": "T5",
        "description": "Chi-square test: channel mix and city",
        "statistic": chi2_statistic,
        "df": t5_df,
        "p_value": t5_p_value,
        "decision": t5_decision
    }
]

results_df = pd.DataFrame(results)

results_df.to_csv("outputs/hypothesis_tests.csv", index=False)

print("\nSaved outputs/hypothesis_tests.csv")
print(results_df)