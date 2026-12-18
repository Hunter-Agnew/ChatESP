"""Validate instruction records and isolate repeated prompts across splits."""

import hashlib
import json
from pathlib import Path


def prompt(row):
    return "\n\n".join(filter(None, (row["instruction"], row["input"])))


def group(row):
    return " ".join(prompt(row).casefold().split())


def load(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected a nonempty JSON array")
    unique = {}
    for index, row in enumerate(raw, 1):
        if (
            not isinstance(row, dict)
            or set(row) != {"instruction", "input", "output"}
            or not all(isinstance(v, str) for v in row.values())
            or not row["instruction"].strip()
            or not row["output"].strip()
        ):
            raise ValueError(f"Invalid instruction record at row {index}")
        unique[tuple(sorted(row.items()))] = {k: v.strip() for k, v in row.items()}
    return len(raw), list(unique.values())


def split(rows, seed=42):
    def rank(key):
        return hashlib.sha256(f"{seed}:{key}".encode()).digest()

    keys = sorted({group(row) for row in rows}, key=rank)
    if len(keys) < 2:
        raise ValueError("Need at least two distinct prompts")
    held = set(keys[: max(1, round(len(keys) / 10))])
    train, valid = [], []
    for row in rows:
        (valid if group(row) in held else train).append(row)
    return train, valid
