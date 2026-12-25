"""Compare council results with the ground truth of a dataset. Standard library only, no API calls.

The ground truth is the specification each dialogue was generated from, not a human label.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import median_low
from typing import Any, Dict, List, Sequence, Set

from analyze.dataset import dialogue_hash, extract_turns, load_dataset, record_label

SATISFACTION_LABELS = {"satisfied", "neutral", "unsatisfied"}


def parse_mistakes(value: str) -> Set[str]:
    """Results store mistakes as "a, b", and "-" for none."""
    return {part.strip() for part in value.split(",")} - {"", "-"}


def match_rows(
    analysis: List[Dict[str, Any]], dataset: List[Dict[str, Any]], dataset_name: str
) -> List[Dict[str, Any]]:
    """Pair every result for `dataset_name` with the ground truth of the same dialogue."""
    truth: Dict[str, Dict[str, Any]] = {}
    for index, record in enumerate(dataset):
        label = record_label(record, index)
        if label in truth:
            raise ValueError(f"dialogue {label} appears twice in the dataset")
        truth[label] = record

    pairs: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for row in analysis:
        # One results file can hold several datasets, and dialogue ids repeat between datasets.
        if row.get("dataset") != dataset_name:
            continue
        chat = row["chat"]
        if chat in seen:
            raise ValueError(f"dialogue {chat} appears twice in the analysis; score one run at a time")
        if chat not in truth:
            raise ValueError(f"dialogue {chat} is in the analysis but not in the dataset")
        seen.add(chat)
        expected = truth[chat].get("ground_truth")
        if not expected:
            raise ValueError(f"dialogue {chat} has no ground_truth")
        if row["satisfaction"] not in SATISFACTION_LABELS:
            raise ValueError(f"dialogue {chat} has unknown satisfaction {row['satisfaction']!r}")

        stored_hash = row.get("dialogue_hash")
        signals = row.get("hidden_unsat_signals")
        pairs.append(
            {
                "chat": chat,
                "scenario": expected["intent"],
                "intent": row["intent"],
                "satisfaction": (expected["satisfaction"], row["satisfaction"]),
                "quality": (int(expected["quality_score"]), int(row["quality_score"])),
                "mistakes": (set(expected["agent_mistakes_main"]), parse_mistakes(row["mistakes"])),
                "hidden": (
                    bool(expected["hidden_dissatisfaction"]),
                    None if signals is None else bool(signals),
                ),
                "same_text": (
                    None
                    if stored_hash is None
                    else stored_hash == dialogue_hash(extract_turns(truth[chat]))
                ),
            }
        )
    if not pairs:
        raise ValueError(f"the analysis holds no results for dataset {dataset_name}")
    return pairs


def detection(expected: Sequence[bool], found: Sequence[bool]) -> Dict[str, int]:
    return {
        "expected": sum(expected),
        "found": sum(found),
        "hits": sum(e and f for e, f in zip(expected, found)),
    }


def score_pairs(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(pairs)
    sat_true = [p["satisfaction"][0] for p in pairs]
    # The most common label, ties resolved by name so that the report is stable.
    sat_constant = min(Counter(sat_true).items(), key=lambda kv: (-kv[1], kv[0]))[0]
    quality_true = [p["quality"][0] for p in pairs]
    quality_constant = median_low(quality_true)

    def quality_metrics(errors: List[int]) -> Dict[str, float]:
        return {
            "exact": sum(e == 0 for e in errors),
            "within_1": sum(e <= 1 for e in errors),
            "mae": sum(errors) / n,
        }

    types = sorted(set().union(*(p["mistakes"][0] | p["mistakes"][1] for p in pairs)))
    with_hidden = [p for p in pairs if p["hidden"][1] is not None]
    return {
        "n": n,
        "satisfaction": {
            "correct": sum(p["satisfaction"][0] == p["satisfaction"][1] for p in pairs),
            "constant": sat_constant,
            "constant_correct": sat_true.count(sat_constant),
        },
        "quality": {
            **quality_metrics([abs(t - c) for t, c in (p["quality"] for p in pairs)]),
            "constant": quality_constant,
            "constant_metrics": quality_metrics([abs(t - quality_constant) for t in quality_true]),
        },
        "any_mistake": detection(
            [bool(p["mistakes"][0]) for p in pairs], [bool(p["mistakes"][1]) for p in pairs]
        ),
        "mistake_types": {
            t: detection([t in p["mistakes"][0] for p in pairs], [t in p["mistakes"][1] for p in pairs])
            for t in types
        },
        "hidden": {
            "n": len(with_hidden),
            **detection([p["hidden"][0] for p in with_hidden], [p["hidden"][1] for p in with_hidden]),
        },
        "text_unknown": sum(p["same_text"] is None for p in pairs),
        "text_changed": sum(p["same_text"] is False for p in pairs),
    }


def ratio(part: float, whole: int) -> str:
    return f"{int(part)}/{whole} = {part / whole:.2f}" if whole else "n/a (0 cases)"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip()

    return "\n".join([line(header), line(["-" * w for w in widths]), *(line(r) for r in rows)])


def detection_row(name: str, d: Dict[str, int]) -> List[str]:
    return [
        name,
        str(d["expected"]),
        str(d["found"]),
        ratio(d["hits"], d["found"]),
        ratio(d["hits"], d["expected"]),
    ]


def format_report(scores: Dict[str, Any]) -> str:
    n, sat, quality = scores["n"], scores["satisfaction"], scores["quality"]
    base = quality["constant_metrics"]
    always_sat, always_score = f"always {sat['constant']}", f"always {quality['constant']}"
    detections = [detection_row("any mistake", scores["any_mistake"])]
    detections += [detection_row(f"  {t}", d) for t, d in scores["mistake_types"].items()]
    if scores["hidden"]["n"]:
        detections.append(detection_row("hidden dissatisfaction", scores["hidden"]))

    lines = [
        f"n = {n} dialogues. Ground truth = generation spec, not a human label.",
        "",
        table(
            ["field", "metric", "council", "constant answer"],
            [
                [
                    "satisfaction",
                    "accuracy",
                    ratio(sat["correct"], n),
                    f"{ratio(sat['constant_correct'], n)} ({always_sat})",
                ],
                [
                    "quality score",
                    "exact",
                    ratio(quality["exact"], n),
                    f"{ratio(base['exact'], n)} ({always_score})",
                ],
                [
                    "quality score",
                    "within 1",
                    ratio(quality["within_1"], n),
                    f"{ratio(base['within_1'], n)} ({always_score})",
                ],
                [
                    "quality score",
                    "mean abs. error",
                    f"{quality['mae']:.2f}",
                    f"{base['mae']:.2f} ({always_score})",
                ],
            ],
        ),
        "",
        table(["detection", "in ground truth", "reported", "precision", "recall"], detections),
        "",
        "intent: not scored. The council writes an open label, the ground truth is one of five scenarios.",
    ]
    if scores["hidden"]["n"] < n:
        lines.append(f"hidden dissatisfaction: not stored for {n - scores['hidden']['n']} of {n} results.")
    if scores["text_changed"]:
        lines.append(
            f"WARNING: for {scores['text_changed']} of {n} results the dialogue text in the dataset "
            "differs from the text the judges read."
        )
    if scores["text_unknown"]:
        lines.append(
            f"NOTE: {scores['text_unknown']} of {n} results have no dialogue_hash, so it is not checked "
            "that the judges read this exact text."
        )
    return "\n".join(lines)


def format_details(pairs: List[Dict[str, Any]]) -> str:
    def names(mistakes: Set[str]) -> str:
        return ", ".join(sorted(mistakes)) or "-"

    return table(
        ["dialogue", "scenario > intent label", "satisfaction", "quality", "mistakes"],
        [
            [
                p["chat"],
                f"{p['scenario']} > {p['intent']}",
                " > ".join(p["satisfaction"]),
                " > ".join(map(str, p["quality"])),
                " > ".join(map(names, p["mistakes"])),
            ]
            for p in pairs
        ],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare council results with the ground truth.")
    parser.add_argument("--analysis", type=Path, required=True, help="Output of analyze.run.")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset the analysis was run on.")
    parser.add_argument(
        "--details", action="store_true", help="Also list every dialogue as: ground truth > council."
    )
    args = parser.parse_args(argv)
    for path in (args.analysis, args.dataset):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    try:
        pairs = match_rows(load_dataset(args.analysis), load_dataset(args.dataset), args.dataset.name)
    except ValueError as exc:
        print(f"Cannot score: {exc}", file=sys.stderr)
        return 1
    except KeyError as exc:
        print(f"Cannot score: a record has no field {exc}", file=sys.stderr)
        return 1
    if args.details:
        print(format_details(pairs), end="\n\n")
    print(format_report(score_pairs(pairs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
