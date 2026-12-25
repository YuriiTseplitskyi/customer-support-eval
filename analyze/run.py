"""Score dialogues with the LLM councils. Needs OPENAI_API_KEY; every dialogue costs 13 API calls."""

import argparse
import asyncio
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, TextIO, Tuple

from dotenv import load_dotenv
from openai import AuthenticationError, NotFoundError, PermissionDeniedError

from analyze.dataset import dialogue_hash, extract_turns, load_dataset, record_label
from analyze.llm_council import ChatEvaluatorAsync, CouncilEngineAsync

# A wrong key or model fails the same way for every dialogue, so the run stops at once.
FATAL_API_ERRORS = (AuthenticationError, PermissionDeniedError, NotFoundError)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score support dialogues with LLM councils.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="One dataset file (.json or .jsonl).")
    source.add_argument("--all-datasets", action="store_true", help="All files in ./datasets.")
    parser.add_argument(
        "--chat-index", type=int, help="Score one dialogue by 0-based index (needs --dataset)."
    )
    parser.add_argument("--limit", type=int, help="Maximum number of dialogues per dataset.")
    parser.add_argument(
        "--random-sample",
        type=int,
        nargs="?",
        const=10,
        help="Score a random sample of dialogues per dataset (10 if no size is given).",
    )
    parser.add_argument("--output", type=Path, default=Path("results/analysis_results.jsonl"))
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace the output file instead of appending."
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or "gpt-4o-mini")
    parser.add_argument("--strict", action="store_true", help="Exit with 1 if any dialogue failed.")
    args = parser.parse_args(argv)

    if args.chat_index is not None:
        if args.all_datasets:
            parser.error("--chat-index requires --dataset")
        if args.random_sample is not None or args.limit is not None:
            parser.error("--chat-index cannot be combined with --random-sample or --limit")
    if args.limit is not None and args.random_sample is not None:
        parser.error("--limit cannot be combined with --random-sample")
    for flag, value in (("--limit", args.limit), ("--random-sample", args.random_sample)):
        if value is not None and value <= 0:
            parser.error(f"{flag} must be greater than 0")
    if args.dataset and not args.dataset.is_file():
        parser.error(f"dataset file not found: {args.dataset}")
    return args


def list_dataset_files(data_dir: Path) -> List[Path]:
    files = list(data_dir.glob("*.json")) + list(data_dir.glob("*.jsonl"))
    return sorted(files, key=lambda path: path.name.lower())


def summarize_result(result: Dict[str, Any], label: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    mistakes = result.get("mistakes", {}).get("agent_mistakes", []) or []
    summary = {
        "chat": label,
        "intent": result["intent"]["intent"],
        "quality_score": result["quality"]["quality_score"],
        "satisfaction": result["satisfaction"]["satisfaction"],
        "hidden_unsat_signals": result["satisfaction"]["hidden_unsat_signals"],
        "mistakes": ", ".join(mistakes) if mistakes else "-",
    }
    reasons = {
        "intent": result["intent"]["reason"],
        "quality": result["quality"]["reason"],
        "satisfaction": result["satisfaction"]["reason"],
        "mistakes": result.get("mistakes", {}).get("mistake_reasons", {}),
    }
    return summary, reasons


async def analyze_dataset(
    evaluator: ChatEvaluatorAsync,
    dataset_path: Path,
    out: TextIO,
    chat_index: int | None = None,
    limit: int | None = None,
    random_sample: int | None = None,
) -> Tuple[int, List[str]]:
    """Score one dataset. Each result is written as soon as it is ready, so a crash keeps the rest."""
    dataset = load_dataset(dataset_path)
    indexes = list(range(len(dataset)))
    mode = "dataset_cli"
    if chat_index is not None:
        if not 0 <= chat_index < len(dataset):
            return 0, [f"{dataset_path.name}: --chat-index {chat_index} is outside 0..{len(dataset) - 1}"]
        indexes, mode = [chat_index], "single_cli"
    elif random_sample is not None:
        indexes = sorted(random.sample(indexes, min(random_sample, len(indexes))))
        mode = "random_sample_cli"
    elif limit is not None:
        indexes = indexes[:limit]

    analyzed = 0
    errors: List[str] = []
    for idx in indexes:
        label = record_label(dataset[idx], idx)
        turns = extract_turns(dataset[idx])
        if not turns:
            errors.append(f"{dataset_path.name}:{label}: no valid turns")
            continue
        try:
            result = await evaluator.evaluate_async(turns)
        except FATAL_API_ERRORS:
            raise
        except Exception as exc:  # one bad dialogue must not stop the run; it is reported at the end
            errors.append(f"{dataset_path.name}:{label}: {type(exc).__name__}: {exc}")
            continue
        summary, reasons = summarize_result(result, label)
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_path.name,
            "mode": mode,
            "dialogue_hash": dialogue_hash(turns),
            **summary,
            "reasons": reasons,
        }
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        analyzed += 1
    return analyzed, errors


async def run(args: argparse.Namespace, evaluator: ChatEvaluatorAsync) -> int:
    paths = [args.dataset] if args.dataset else list_dataset_files(Path("datasets"))
    if not paths:
        print("No dataset files in ./datasets.", file=sys.stderr)
        return 1

    total = 0
    all_errors: List[str] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w" if args.overwrite else "a", encoding="utf-8", newline="\n") as out:
        for path in paths:
            try:
                analyzed, errors = await analyze_dataset(
                    evaluator, path, out, args.chat_index, args.limit, args.random_sample
                )
            except FATAL_API_ERRORS as exc:
                print(f"Stopped: {exc}\nResults so far are in {args.output}.", file=sys.stderr)
                return 1
            total += analyzed
            all_errors.extend(errors)
            print(f"[DATASET] {path.name}: analyzed={analyzed} errors={len(errors)}")

    print(f"[DONE] analyzed={total} errors={len(all_errors)} output={args.output}")
    for err in all_errors:
        print(f"- {err}")
    return 1 if all_errors and (args.strict or total == 0) else 0


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY in .env or in the environment.", file=sys.stderr)
        return 2
    evaluator = ChatEvaluatorAsync(CouncilEngineAsync(model_name=args.model))
    return asyncio.run(run(args, evaluator))


if __name__ == "__main__":
    raise SystemExit(main())
