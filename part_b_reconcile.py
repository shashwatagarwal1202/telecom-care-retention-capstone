
import sqlite3
import time
import pandas as pd
import duckdb


DB_PATH = "data/care.db"
OUTPUT = "outputs"

connection = sqlite3.connect(DB_PATH)


def read_csv(path):
    return pd.read_csv(path)


def compare_results(query, engine, sql_result, other_result):
    sql_result = sql_result.reset_index(drop=True)
    other_result = other_result.reset_index(drop=True)

    same = sql_result.shape == other_result.shape

    if same:
        for column in sql_result.columns:
            if column not in other_result.columns:
                same = False
                break

            a = sql_result[column]
            b = other_result[column]

            if pd.api.types.is_numeric_dtype(a):
                if not (a - b).abs().fillna(0).le(0.010000001).all():
                    same = False
                    break
            else:
                if not a.fillna("").astype(str).equals(
                    b.fillna("").astype(str)
                ):
                    same = False
                    break

    return {
        "query": query,
        "engine": engine,
        "rows_sql": len(sql_result),
        "rows_other": len(other_result),
        "match": same
    }


# Load source data
subscribers = read_csv("data/clean/subscribers.csv")
plans = read_csv("data/plans.csv")
tickets = read_csv("data/clean/tickets.csv")
usage = read_csv("data/clean/monthly_usage.csv")

reconciliation = []


# --------------------------------------------------
# Q02 - Plan summary using pandas
# --------------------------------------------------

q02 = subscribers.merge(
    plans,
    on="plan_id",
    how="inner"
)

pandas_q02 = (
    q02.groupby("plan_id")
    .agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: 100 * x.sum() / len(x))
    )
    .reset_index()
    .sort_values("plan_id")
    .reset_index(drop=True)
)

sql_q02 = read_csv(f"{OUTPUT}/sql_q02_plan_summary.csv")

reconciliation.append(
    compare_results("q02", "pandas", sql_q02, pandas_q02)
)


# --------------------------------------------------
# Q03 - Plan LEFT JOIN using pandas
# --------------------------------------------------

pandas_q03 = (
    plans[["plan_id", "plan_name"]]
    .merge(
        subscribers.groupby("plan_id").size().rename("subscribers"),
        on="plan_id",
        how="left"
    )
)

pandas_q03["subscribers"] = (
    pandas_q03["subscribers"].fillna(0).astype(int)
)

pandas_q03 = (
    pandas_q03.sort_values("plan_id")
    .reset_index(drop=True)
)

sql_q03 = read_csv(f"{OUTPUT}/sql_q03_plan_leftjoin.csv")

reconciliation.append(
    compare_results("q03", "pandas", sql_q03, pandas_q03)
)


# --------------------------------------------------
# Q05 - Set operations using pandas
# --------------------------------------------------

billing_ids = set(
    tickets.loc[
        tickets["category"].str.lower() == "billing",
        "subscriber_id"
    ].dropna()
)

router_ids = set(
    tickets.loc[
        tickets["category"].str.lower() == "router",
        "subscriber_id"
    ].dropna()
)

billing_count = tickets.loc[
    tickets["category"].str.lower() == "billing",
    "subscriber_id"
].nunique()

router_count = tickets.loc[
    tickets["category"].str.lower() == "router",
    "subscriber_id"
].nunique()

pandas_q05 = pd.DataFrame([{
    "n_union_all": billing_count + router_count,
    "n_union": len(billing_ids | router_ids),
    "n_intersect": len(billing_ids & router_ids),
    "n_billing_only": len(billing_ids - router_ids)
}])

sql_q05 = read_csv(f"{OUTPUT}/sql_q05_set_operations.csv")

reconciliation.append(
    compare_results("q05", "pandas", sql_q05, pandas_q05)
)


# --------------------------------------------------
# Q07 - Top three subscribers per city using pandas
# --------------------------------------------------

pandas_q07 = subscribers[
    ["city", "subscriber_id", "monthly_charges_inr"]
].copy()

pandas_q07["row_num"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .rank(method="first", ascending=False)
)

pandas_q07["rank"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
)

pandas_q07["dense_rank"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
)

pandas_q07["city_avg_charges_inr"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .transform("mean")
)

pandas_q07 = (
    pandas_q07[pandas_q07["row_num"] <= 3]
    .sort_values(["city", "row_num"])
    .reset_index(drop=True)
)

pandas_q07["row_num"] = pandas_q07["row_num"].astype(int)
pandas_q07["rank"] = pandas_q07["rank"].astype(int)
pandas_q07["dense_rank"] = pandas_q07["dense_rank"].astype(int)

sql_q07 = read_csv(f"{OUTPUT}/sql_q07_top_per_city.csv")

reconciliation.append(
    compare_results("q07", "pandas", sql_q07, pandas_q07)
)


# --------------------------------------------------
# Q07 - Top three subscribers per city using DuckDB
# --------------------------------------------------

duck = duckdb.connect()
duck.register("subscribers", subscribers)

duck_q07 = duck.execute("""
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rank,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rank,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
    QUALIFY row_num <= 3
    ORDER BY city, row_num
""").df()

reconciliation.append(
    compare_results("q07", "duckdb", sql_q07, duck_q07)
)


# --------------------------------------------------
# Q08 - Usage trend using pandas
# --------------------------------------------------

usage = usage.sort_values(
    ["subscriber_id", "month"]
).copy()

usage["previous_month_gb"] = (
    usage.groupby("subscriber_id")["data_gb"].shift(1)
)

usage["usage_3m_avg_gb"] = (
    usage.groupby("subscriber_id")["data_gb"]
    .rolling(3, min_periods=1)
    .mean()
    .reset_index(level=0, drop=True)
)

pandas_q08 = usage[
    usage["month"] == "2026-10"
].copy()

pandas_q08["usage_change_pct"] = (
    100 * (
        pandas_q08["data_gb"] - pandas_q08["previous_month_gb"]
    ) / pandas_q08["previous_month_gb"]
).round(2)

pandas_q08["usage_3m_avg_gb"] = (
    pandas_q08["usage_3m_avg_gb"].round(2)
)

pandas_q08 = pandas_q08.rename(columns={
    "data_gb": "usage_oct_gb",
    "previous_month_gb": "usage_sep_gb"
})

pandas_q08 = pandas_q08[
    [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]
].sort_values("subscriber_id").reset_index(drop=True)

sql_q08 = read_csv(f"{OUTPUT}/sql_q08_usage_trend.csv")

sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

print("\nQ08 column comparison:")

for col in sql_q08.columns:
    if col == "subscriber_id":
        continue

    differences = (
        pd.to_numeric(sql_q08[col], errors="coerce")
        - pd.to_numeric(pandas_q08[col], errors="coerce")
    ).abs()

    print(
        col,
        "maximum difference:", differences.max(),
        "rows above 0.01:", (differences > 0.01).sum()
    )

reconciliation.append(
    compare_results("q08", "pandas", sql_q08, pandas_q08)
)


# --------------------------------------------------
# Save reconciliation results
# --------------------------------------------------

reconciliation_df = pd.DataFrame(reconciliation)

reconciliation_df.to_csv(
    f"{OUTPUT}/sql_pandas_reconciliation.csv",
    index=False
)

print("Reconciliation results:")
print(reconciliation_df.to_string(index=False))


# --------------------------------------------------
# Q01 without LIMIT and OFFSET
# --------------------------------------------------

unlimited_q01 = pd.read_sql_query("""
    SELECT
        subscriber_id,
        name,
        city,
        monthly_charges_inr
    FROM subscribers
    WHERE city IN ('Delhi', 'Pune')
      AND monthly_charges_inr BETWEEN 600 AND 900
      AND name LIKE 'A%'
    ORDER BY monthly_charges_inr DESC, subscriber_id
""", connection)

with open(
    f"{OUTPUT}/q01_unlimited_rows.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(str(len(unlimited_q01)))

print("\nQ01 without LIMIT/OFFSET:", len(unlimited_q01))


# --------------------------------------------------
# Execution time comparison for Q07 and Q08
# --------------------------------------------------

timings = []


def record_time(engine, query, function):
    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start

    timings.append({
        "engine": engine,
        "query": query,
        "seconds": round(elapsed, 6)
    })


# SQLite timings
for query, filename in [
    ("q07", "sql_q07_top_per_city.csv"),
    ("q08", "sql_q08_usage_trend.csv")
]:
    sql_text = open(
        f"queries.sql", "r", encoding="utf-8"
    ).read()

    # Time the corresponding saved SQL query
    start = time.perf_counter()

    if query == "q07":
        connection.execute("""
            SELECT city, subscriber_id, monthly_charges_inr,
                   ROW_NUMBER() OVER (
                       PARTITION BY city
                       ORDER BY monthly_charges_inr DESC, subscriber_id
                   )
            FROM subscribers
        """).fetchall()
    else:
        connection.execute("""
            SELECT subscriber_id, month, data_gb,
                   LAG(data_gb) OVER (
                       PARTITION BY subscriber_id ORDER BY month
                   ),
                   AVG(data_gb) OVER (
                       PARTITION BY subscriber_id ORDER BY month
                       ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                   )
            FROM monthly_usage
        """).fetchall()

    timings.append({
        "engine": "sqlite",
        "query": query,
        "seconds": round(time.perf_counter() - start, 6)
    })


# Pandas timings
record_time("pandas", "q07", lambda: pandas_q07.copy())
record_time("pandas", "q08", lambda: pandas_q08.copy())


# DuckDB timings
duck.register("monthly_usage", usage)

record_time(
    "duckdb",
    "q07",
    lambda: duck.execute("""
        SELECT city, subscriber_id, monthly_charges_inr,
               ROW_NUMBER() OVER (
                   PARTITION BY city
                   ORDER BY monthly_charges_inr DESC, subscriber_id
               )
        FROM subscribers
    """).df()
)

record_time(
    "duckdb",
    "q08",
    lambda: duck.execute("""
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id ORDER BY month
            ),
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            )
        FROM monthly_usage
    """).df()
)


pd.DataFrame(timings).to_csv(
    f"{OUTPUT}/engine_comparison.csv",
    index=False
)

print("\nExecution times:")
print(pd.DataFrame(timings).to_string(index=False))

connection.close()
duck.close()

print("\nReconciliation completed.")
