"""Small, inspectable retrieval checks. Each target is a unique phrase in a demo prompt."""

from .data import load, prompt
from .retrieval import Index

CASES = (
    ("Which components communicate over the NoC?", "network on chip"),
    ("Why use an on-chip network?", "network on chip"),
    ("How can I calculate speedup?", "accelerator speedup"),
    ("Should transfer time count when timing the accelerator?", "accelerator speedup"),
    ("What goes inside a tile?", "a tile"),
    ("What work can DMA offload?", "DMA"),
    ("How can I validate a hardware accelerator?", "software reference"),
    ("How should I compare results to a software reference?", "software reference"),
    ("When can a pipeline stall?", "backpressure"),
    ("How can I avoid a stale cache read?", "cache coherence"),
    ("Why does throughput improve without reducing latency?", "latency and throughput"),
    ("What is the delay for a single operation?", "latency and throughput"),
    ("How do I bake bread?", None),
    ("Where is the moon?", None),
)


def benchmark(path):
    _, rows = load(path)
    index = Index(rows)
    checks = []
    for question, phrase in CASES:
        if phrase is not None:
            (expected,) = [prompt(r) for r in rows if phrase in prompt(r)]
        else:
            expected = None
        hit = index.find(question)
        actual = prompt(hit) if hit else None
        checks.append(
            {
                "question": question,
                "expected": expected,
                "actual": actual,
                "pass": actual == expected,
            }
        )
    return {
        "passed": sum(check["pass"] for check in checks),
        "total": len(checks),
        "checks": checks,
    }
