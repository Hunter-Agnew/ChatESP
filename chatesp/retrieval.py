"""A transparent lexical baseline. Answers come directly from the supplied file."""

import math
import re
from collections import Counter

from .data import prompt

STOP = set(
    "a an are as at be can do does for how i in is it of on or the to what why with esp".split()
)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


class Index:
    def __init__(self, rows):
        self.rows = rows
        self.docs = [
            Counter(t for t in tokens(prompt(r)) if t not in STOP) for r in rows
        ]
        df = Counter(t for doc in self.docs for t in doc)
        self.idf = {t: math.log((len(rows) + 1) / (n + 0.5)) for t, n in df.items()}
        self.avg = sum(d.total() for d in self.docs) / len(rows) or 1

        self.postings = {t: [] for t in df}
        for i, doc in enumerate(self.docs):
            norm = 1.2 * (0.25 + 0.75 * doc.total() / self.avg)
            for t, freq in doc.items():
                self.postings[t].append((i, self.idf[t] * freq * 2.2 / (freq + norm)))

    def find(self, question):
        scores = Counter()
        for term in sorted(set(tokens(question))):
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight
        if not scores:
            return None
        return self.rows[max(scores, key=lambda i: (scores[i], -i))]


def overlap(answer, reference):
    a, b = Counter(tokens(answer)), Counter(tokens(reference))
    return 2 * (a & b).total() / max(1, a.total() + b.total())


def evaluate(train, valid):
    index = Index(train)
    matched = 0
    scores = []
    for row in valid:
        hit = index.find(prompt(row))
        matched += int(hit is not None)
        scores.append(overlap(hit["output"], row["output"]) if hit else 0)
    return {
        "validation": len(valid),
        "retrieved": matched,
        "mean_answer_token_f1": round(sum(scores) / len(scores), 4),
    }
