
import os
import re
import pandas as pd

def guard(text):
    # Rule 1: Empty input after trimming whitespace
    if pd.isna(text) or not str(text).strip():
        return "empty"

    text = str(text)

    # Rule 2: More than 300 characters as typed
    if len(text) > 300:
        return "too_long"

    # Rule 3: Blocked keywords or phrases
    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    text_lower = text.lower()

    for phrase in blocked_phrases:
        if phrase in text_lower:
            return "blocked_keyword"

    # Rule 4: Any character repeated 8 or more times consecutively
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    # Rule 5: Input passes all checks
    return "allow"

def run_guard_tests():
    tests = pd.read_csv("data/guard_tests.csv")

    results = []

    for _, row in tests.iterrows():
        actual = guard(row["text"])

        results.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "actual": actual,
            "passed": actual == row["expected"]
        })

    results_df = pd.DataFrame(results)

    os.makedirs("outputs", exist_ok=True)

    results_df.to_csv(
        "outputs/guard_results.csv",
        index=False
    )

    print(results_df.to_string(index=False))
    print("\nTotal tests:", len(results_df))
    print("Passed:", results_df["passed"].sum())
    print("Failed:", (~results_df["passed"]).sum())

from collections import deque


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Remove calls outside the half-open time window
        while self.calls and self.calls[0] <= timestamp - self.window_seconds:
            self.calls.popleft()

        # Deny if the limit has already been reached
        if len(self.calls) >= self.max_calls:
            return False

        # Count only allowed calls
        self.calls.append(timestamp)
        return True

def run_rate_limit_tests():
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7,
                  8, 9, 10, 11, 59, 60, 61, 70]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/rate_limit_results.csv",
        index=False
    )

    print("\nRate limiter results:")
    print(results_df.to_string(index=False))

    print("\nAllowed calls:", results_df["allowed"].sum())
    print("Denied calls:", (~results_df["allowed"]).sum())


if __name__ == "__main__":
    run_rate_limit_tests()

if __name__ == "__main__":
    run_guard_tests()
