"""Compare the label distributions of a dataset with their targets. No API calls."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from generate.config import DISTR, HIDDEN_DISSATISFACTION_IF_RESOLVED, SUB_SCENARIOS

ALLOWED_DEVIATION = 0.05

Row = Tuple[str, str, float, float]  # section, value, target share, share in the dataset


def shares(values: List[str]) -> Dict[str, float]:
    return {value: count / len(values) for value, count in Counter(values).items()}


def compare(records: List[Dict[str, Any]]) -> List[Row]:
    specs = [r["generation_spec"] for r in records]
    with_mistakes = [s for s in specs if s["mistakes_present"]]
    resolved = [s for s in specs if s["outcome"] == "resolved"]

    def values(field: str, subset: List[Dict[str, Any]] = specs) -> List[str]:
        return [str(s[field]).lower() for s in subset]

    p_hidden = HIDDEN_DISSATISFACTION_IF_RESOLVED
    plain = ("scenario", "complexity", "outcome", "conflict_level", "agent_tone", "mistakes_present")
    sections = [
        *((name, DISTR[name], values(name)) for name in plain),
        (
            "num_mistakes if present",
            DISTR["num_mistakes_if_present"],
            values("num_mistakes", with_mistakes),
        ),
        (
            "hidden_dissatisfaction if resolved",
            {"false": 1 - p_hidden, "true": p_hidden},
            values("hidden_dissatisfaction", resolved),
        ),
        *(
            (
                f"sub_scenario of {scenario}",
                {sub: 1 / len(subs) for sub in subs},
                [s["sub_scenario"] for s in specs if s["scenario"] == scenario],
            )
            for scenario, subs in SUB_SCENARIOS.items()
        ),
    ]
    rows: List[Row] = []
    for section, target, observed in sections:
        actual = shares(observed)
        for value in [*target, *sorted(set(actual) - set(target))]:
            rows.append((section, value, target.get(value, 0.0), actual.get(value, 0.0)))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare dataset distributions with the targets.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/dataset_openai_500.jsonl"))
    args = parser.parse_args(argv)
    if not args.dataset.is_file():
        parser.error(f"file not found: {args.dataset}")

    with args.dataset.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    rows = compare(records)
    off = 0
    section = None
    for name, value, target, actual in rows:
        if name != section:
            section = name
            print(f"\n{name}")
        within = abs(actual - target) <= ALLOWED_DEVIATION
        off += not within
        print(f"  {value:<42} target {target:5.1%}  actual {actual:5.1%}{'' if within else '  OFF'}")
    print(
        f"\n{len(records)} dialogues, {len(rows) - off} of {len(rows)} shares "
        f"within {ALLOWED_DEVIATION * 100:.0f} percentage points of the target."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
