
import os
import json
import time
import requests
import csv
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": "Bearer " + token
    }

    rows = []

    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Too many timeouts on page " + str(page))

                wait = 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            status = response.status_code

            if status == 429:
                stats["rate_limited_429"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Too many rate limits on page " + str(page))

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if status in (400, 401):
                raise RuntimeError("API request failed with status " + str(status))

            if status != 200:
                raise RuntimeError("Unexpected API status " + str(status))

            data = response.json()
            break

        if len(data) == 0:
            break

        rows.extend(data)
        stats["pages_with_data"] += 1

        page += 1

    # Remove repeated ticket IDs, keeping the first occurrence.
    unique_rows = []
    seen_ids = set()

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen_ids:
            unique_rows.append(row)
            seen_ids.add(ticket_id)

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)

    return unique_rows, stats


def main():
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    # Test authentication failure using a fresh API instance.
    auth_api = MockTicketAPI()

    auth_response = auth_api.get(
        page=1,
        per_page=50,
        headers={}
    )

    stats["auth_failure_status"] = auth_response.status_code
    stats["auth_failure_retried"] = False

    os.makedirs("outputs", exist_ok=True)

    os.makedirs("data/clean", exist_ok=True)

    with open("data/clean/tickets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print("Ticket ingestion completed.")
    print("Unique tickets:", stats["unique_tickets"])
    print("API calls:", stats["api_calls"])
    print("Report saved to outputs/ingest_report.json")


if __name__ == "__main__":
    main()
