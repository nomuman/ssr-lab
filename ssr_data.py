import json
import math
from pathlib import Path


def load_responses(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def nonempty(text):
    return isinstance(text, str) and bool(text.strip())


def valid_id(value):
    return type(value) is int or nonempty(value)


def read_concept(path, extracts_path=None, labels_path=None):
    data = load_responses(path)
    if not isinstance(data, dict) or not nonempty(data.get("concept")):
        raise ValueError("Expected a concept with a name")
    prices = data.get("prices")
    if (
        not isinstance(prices, list)
        or len(prices) != 2
        or not all(type(n) in (int, float) and math.isfinite(n) for n in prices)
        or prices[0] >= prices[1]
    ):
        raise ValueError("Provide two prices in ascending order")

    people = data.get("personas")
    if not isinstance(people, list) or not people:
        raise ValueError("Provide at least one persona")
    ids = set()
    for person in people:
        if not isinstance(person, dict) or not valid_id(person.get("id")) or not nonempty(person.get("segment")):
            raise ValueError("Each persona needs an ID and segment")
        ids.add(person["id"])
    if len({str(x) for x in ids}) != len(people):
        raise ValueError("Each persona needs a unique ID")

    remaining = {(pid, price) for pid in ids for price in prices}
    rows = data.get("responses")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of responses")
    for number, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or not valid_id(row.get("persona_id"))
            or type(row.get("price")) not in (int, float)
            or (row["persona_id"], row["price"]) not in remaining
            or not nonempty(row.get("text"))
        ):
            raise ValueError(f"Invalid or duplicate response in row {number}")
        remaining.remove((row["persona_id"], row["price"]))
    if remaining:
        raise ValueError("Missing a response for a persona and price")

    keys = {f"{row['persona_id']}@{row['price']}" for row in rows}
    extracts = load_responses(extracts_path) if extracts_path else None
    if extracts_path and (
        not isinstance(extracts, dict) or set(extracts) != keys or not all(map(nonempty, extracts.values()))
    ):
        raise ValueError("Provide one nonempty extract per response")
    labels = load_responses(labels_path) if labels_path else None
    if labels_path and (
        not isinstance(labels, dict)
        or set(labels) != keys
        or not all(type(n) is int and 1 <= n <= 5 for n in labels.values())
    ):
        raise ValueError("Provide one integer reference label from 1 to 5 per response")
    return data, extracts, labels
