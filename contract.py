
import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "rule": "one sentence"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!!!", " ").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "Write only valid JSON following this contract.\n"
        + contract_text
        + "\n"
    )

    if feedback:
        prompt += "Your previous response was invalid: " + feedback + "\n"

    prompt += "MESSAGE: " + clean_for_prompt(text)

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Response is not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object")

    return result


def check(result):
    problems = []
    extra_keys = set(result) - set(CONTRACT)
    for key in extra_keys:
        problems.append("unexpected key: " + key)

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key: " + key)
            continue

        value = result[key]
        expected = rule["type"]

        if isinstance(expected, list):
            valid_type = (
                (value is None and "null" in expected)
                or (
                    isinstance(value, str)
                    and "string" in expected
                )
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and "number" in expected
                )
            )
        elif expected == "string":
            valid_type = isinstance(value, str)
        elif expected == "boolean":
            valid_type = isinstance(value, bool)
        else:
            valid_type = False

        if not valid_type:
            problems.append("wrong type: " + key)
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("invalid value for: " + key)

    return problems
