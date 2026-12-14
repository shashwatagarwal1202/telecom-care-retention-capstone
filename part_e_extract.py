
import os
import pandas as pd

from contract import build_prompt, parse, check
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
            problems = check(result)
        except ValueError as exc:
            result = None
            problems = [str(exc)]

        if not problems:
            return result, attempt, total_prompt_chars, None

        feedback = "; ".join(problems)

    return None, max_attempts, total_prompt_chars, feedback


def main():
    os.makedirs("outputs", exist_ok=True)

    tickets = pd.read_csv("data/clean/tickets.csv").head(300)

    tradeoff_rows = []
    final_results = []

    for max_attempts in [1, 2, 3]:
        accepted = 0
        rejected = 0
        total_attempts = 0
        total_prompt_chars = 0
        results = []

        for _, ticket in tickets.iterrows():
            result, attempts, prompt_chars, failure_reason = extract(
                str(ticket["ticket_id"]),
                str(ticket["text"]),
                max_attempts
            )

            total_attempts += attempts
            total_prompt_chars += prompt_chars

            row = {
                "ticket_id": ticket["ticket_id"],
                "accepted": result is not None,
                "attempts": attempts,
                "failure_reason": failure_reason
            }

            if result is not None:
                accepted += 1
                row.update(result)
            else:
                rejected += 1

            results.append(row)

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": total_attempts / len(tickets),
            "prompt_chars": total_prompt_chars
        })

        if max_attempts == 3:
            final_results = results

        print(
            "max_attempts:", max_attempts,
            "| accepted:", accepted,
            "| rejected:", rejected,
            "| mean_attempts:", round(total_attempts / len(tickets), 4),
            "| prompt_chars:", total_prompt_chars
        )

    pd.DataFrame(tradeoff_rows).to_csv(
        "outputs/extraction_tradeoff.csv", index=False
    )

    pd.DataFrame(final_results).to_csv(
        "outputs/extraction_results.csv", index=False
    )

    accepted_results = pd.DataFrame(final_results)
    accepted_results = accepted_results[
        accepted_results["accepted"] == True
    ]

    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    ticket_categories = tickets[["ticket_id", "category"]]

    quality = accepted_results.merge(
        ticket_categories,
        on="ticket_id",
        how="left"
    )

    quality["expected_issue_type"] = quality["category"].map(category_map)

    issue_type_agreement = (
        quality["issue_type"] == quality["expected_issue_type"]
    ).mean()

    pd.DataFrame([{
        "accepted": len(quality),
        "issue_type_agreement": issue_type_agreement
    }]).to_csv("outputs/extraction_quality.csv", index=False)

    print("Issue type agreement:", round(issue_type_agreement, 4))

    print("\nSaved:")
    print("outputs/extraction_tradeoff.csv")
    print("outputs/extraction_results.csv")


if __name__ == "__main__":
    main()
