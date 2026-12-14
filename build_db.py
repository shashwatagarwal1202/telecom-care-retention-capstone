
import csv
import os
import sqlite3


DB_PATH = "data/care.db"


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():

    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Start with a fresh database
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    # Create the five tables
    with open("schema.sql", "r", encoding="utf-8") as file:
        connection.executescript(file.read())

    # Load plans
    plans = read_csv("data/plans.csv")

    connection.executemany(
        """
        INSERT INTO plans
        (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["plan_id"],
                r["plan_name"],
                r["line"],
                float(r["monthly_price_inr"]),
                int(r["data_cap_gb"])
            )
            for r in plans
        ]
    )

    # Load subscribers
    subscribers = read_csv("data/clean/subscribers.csv")

    connection.executemany(
        """
        INSERT INTO subscribers
        (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                int(r["support_calls_30d"]),
                1 if r["autopay"].strip().lower() == "yes" else 0,
                r["signup_date"] or None,
                r["cancellation_reason"] or None,
                int(r["retention_offer_declined"]),
                int(r["churned"])
            )
            for r in subscribers
        ]
    )

    # Load agents
    agents = read_csv("data/agents.csv")

    connection.executemany(
        """
        INSERT INTO agents
        (agent_id, agent_name, city, hours_before, hours_after)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["agent_id"],
                r["agent_name"],
                r["city"],
                float(r["hours_before"]),
                float(r["hours_after"])
            )
            for r in agents
        ]
    )

    # Load tickets
    tickets = read_csv("data/clean/tickets.csv")

    connection.executemany(
        """
        INSERT INTO tickets
        (
            ticket_id, subscriber_id, created_at, category,
            channel, priority, city, agent_id,
            resolution_hours, text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["ticket_id"],
                r["subscriber_id"],
                r["created_at"],
                r["category"],
                r["channel"],
                r["priority"],
                r["city"],
                r["agent_id"],
                float(r["resolution_hours"])
                if r["resolution_hours"].strip() else None,
                r["text"]
            )
            for r in tickets
        ]
    )

    # Load monthly usage
    usage = read_csv("data/clean/monthly_usage.csv")

    connection.executemany(
        """
        INSERT INTO monthly_usage
        (subscriber_id, month, data_gb)
        VALUES (?, ?, ?)
        """,
        [
            (
                r["subscriber_id"],
                r["month"],
                float(r["data_gb"])
            )
            for r in usage
        ]
    )

    connection.commit()

    # Test database constraints
    import pandas as pd

    constraint_results = []

    def run_constraint_test(test_name, sql, values):
        connection.execute("SAVEPOINT constraint_test")

        raised = False
        message = ""

        try:
            connection.execute(sql, values)
        except sqlite3.IntegrityError as error:
            raised = True
            message = str(error)

        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")

        constraint_results.append({
            "test": test_name,
            "raised": raised,
            "message": message
        })

    # Get an existing subscriber
    existing = connection.execute(
        "SELECT * FROM subscribers LIMIT 1"
    ).fetchone()

    columns = [
        "subscriber_id", "name", "phone", "city", "plan_id",
        "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined",
        "churned", "country"
    ]

    subscriber = dict(zip(columns, existing))

    # 1. Unknown plan
    run_constraint_test(
        "fk_unknown_plan",
        """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, support_calls_30d,
         autopay, retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "STEST01", "Test User", "9990000001", "Mumbai",
            "P99", "month-to-month", 12, 499, 0, 0, 0, 0
        )
    )

    # 2. Duplicate primary key
    run_constraint_test(
        "pk_duplicate",
        """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, support_calls_30d,
         autopay, retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            subscriber["subscriber_id"], "Test User", "9990000002",
            "Mumbai", subscriber["plan_id"], "month-to-month",
            12, 499, 0, 0, 0, 0
        )
    )

    # 3. Duplicate phone
    run_constraint_test(
        "unique_phone",
        """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, support_calls_30d,
         autopay, retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "STEST03", "Test User", subscriber["phone"],
            "Mumbai", subscriber["plan_id"], "month-to-month",
            12, 499, 0, 0, 0, 0
        )
    )

    # 4. NULL name
    run_constraint_test(
        "not_null_name",
        """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, support_calls_30d,
         autopay, retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "STEST04", None, "9990000004", "Mumbai",
            subscriber["plan_id"], "month-to-month",
            12, 499, 0, 0, 0, 0
        )
    )

    # 5. Unknown subscriber in ticket
    agent_id = connection.execute(
        "SELECT agent_id FROM agents LIMIT 1"
    ).fetchone()[0]

    run_constraint_test(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets
        (ticket_id, subscriber_id, created_at, category,
         channel, priority, city, agent_id, resolution_hours, text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "TSTEST01", "S9999", "2026-01-01",
            "Billing", "Phone", "High", "Mumbai",
            agent_id, 2.0, "Constraint test"
        )
    )

    # 6. Check default values
    connection.execute("SAVEPOINT default_test")

    connection.execute(
        """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, autopay,
         retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "STEST06", "Default Test", "9990000006",
            "Mumbai", subscriber["plan_id"], "month-to-month",
            12, 499, 0, 0, 0
        )
    )

    defaults = connection.execute(
        """
        SELECT country, support_calls_30d
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        ("STEST06",)
    ).fetchone()

    constraint_results.append({
        "test": "defaults",
        "raised": False,
        "message": f"country={defaults[0]};support_calls_30d={defaults[1]}"
    })

    connection.execute("ROLLBACK TO default_test")
    connection.execute("RELEASE default_test")

    # Save test results
    pd.DataFrame(constraint_results).to_csv(
        "outputs/constraint_tests.csv",
        index=False
    )

    print("\nConstraint tests:")
    print(pd.DataFrame(constraint_results).to_string(index=False))

    # Get row counts
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    report = []

    for table in tables:
        count = connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        report.append(f"{table}: {count}")

    with open(
        "outputs/db_counts.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(report))

    print("Database created successfully.")
    print("\n".join(report))

    connection.close()


if __name__ == "__main__":
    main()
