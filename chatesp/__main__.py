"""Command-line interface. Only the hosted command sends a question to OpenAI."""

import argparse
import json
from pathlib import Path

from . import data, models
from .benchmark import benchmark
from .retrieval import Index, evaluate

DEMO = Path(__file__).with_name("demo.json")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chatesp")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", help="Check 14 public retrieval examples")
    for name in ("audit", "evaluate", "ask", "train", "compare", "hosted"):
        sub = commands.add_parser(name)
        if name in ("audit", "evaluate", "ask", "train"):
            sub.add_argument("--data", type=Path, default=DEMO)
        if name in ("ask", "compare", "hosted"):
            sub.add_argument("question")
        if name == "train":
            sub.add_argument("--out", required=True)
            sub.add_argument("--steps", type=int, default=-1)
        if name == "compare":
            sub.add_argument("--adapter", type=Path, required=True)
        if name == "hosted":
            sub.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmark":
            result = benchmark(DEMO)
        elif args.command == "hosted":
            result = {"hosted": models.hosted(args.question, args.model)}
        elif args.command == "compare":
            if not all(
                (args.adapter / name).is_file()
                for name in ("adapter_config.json", "adapter_model.safetensors")
            ):
                raise ValueError("Expected a local adapter directory")
            result = models.compare(args.question, args.adapter)
        else:
            total, rows = data.load(args.data)
            if args.command == "audit":
                train, valid = data.split(rows)
                result = {
                    "records": total,
                    "duplicates": total - len(rows),
                    "unique": len(rows),
                    "prompts": len({data.group(r) for r in rows}),
                    "train": len(train),
                    "validation": len(valid),
                }
            elif args.command == "evaluate":
                result = evaluate(*data.split(rows))
            elif args.command == "ask":
                hit = Index(rows).find(args.question)
                result = (
                    {
                        "method": "retrieval",
                        "match": data.prompt(hit),
                        "answer": hit["output"],
                    }
                    if hit
                    else {"method": "retrieval", "match": None}
                )
            else:
                if args.steps < 1 and args.steps != -1:
                    raise ValueError("Use a positive step count or -1 for three epochs")
                models.train(rows, args.out, args.steps)
                return
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
