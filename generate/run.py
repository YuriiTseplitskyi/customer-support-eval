"""Generate a synthetic support-dialogue dataset. The spec sampling is deterministic by seed."""

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple

from dotenv import load_dotenv
from openai import AuthenticationError, NotFoundError, PermissionDeniedError
from pydantic import BaseModel, Field, field_validator

from generate.config import (
    DIALOGUE_LENGTH_BOUNDS,
    DISTR,
    GENERATOR_VERSION,
    HIDDEN_DISSATISFACTION_IF_RESOLVED,
    MAJOR_MISTAKES,
    MISTAKE_CATEGORY_WEIGHTS,
    MISTAKE_POOLS,
    SCENARIO_MAIN_BIAS,
    SUB_SCENARIOS,
    SUB_TO_MAIN,
)
from shared.chatgpt import ChatGPTWrapper
from shared.prompts import GENERATION_SYSTEM_PROMPT

# A wrong key or model fails the same way for every dialogue, so the run stops at once.
FATAL_API_ERRORS = (AuthenticationError, PermissionDeniedError, NotFoundError)

TARGET_MISTAKES_PRESENT = DISTR["mistakes_present"]["true"]
TARGET_OUTCOME_NOT_RESOLVED = DISTR["outcome"]["not_resolved"]
MISTAKES_PRESENT_IF_NOT_NOT_RESOLVED = (TARGET_MISTAKES_PRESENT - TARGET_OUTCOME_NOT_RESOLVED) / (
    1.0 - TARGET_OUTCOME_NOT_RESOLVED
)
NUM_MISTAKES_IF_NON_LOW = {"1": 0.20, "2": 0.60, "3": 0.20}


class DialogueMessageModel(BaseModel):
    role: Literal["client", "agent"]
    text: str = Field(min_length=1, max_length=1200)


class DialogueJSONModel(BaseModel):
    messages: List[DialogueMessageModel]

    @field_validator("messages")
    @classmethod
    def validate_turn_taking(cls, v: List[DialogueMessageModel]) -> List[DialogueMessageModel]:
        if not v:
            raise ValueError("messages must not be empty")
        if v[0].role != "client":
            raise ValueError("first message must be client")
        if any(previous.role == current.role for previous, current in zip(v, v[1:])):
            raise ValueError("messages must strictly alternate roles")
        return v


def make_rng(seed: int) -> random.Random:
    return random.Random(seed)


def weighted_choice(rng: random.Random, weights_dict: Dict[str, float]) -> str:
    total = sum(weights_dict.values())
    x = rng.random() * total
    cumulative = 0.0
    for key, weight in weights_dict.items():
        cumulative += weight
        if x <= cumulative:
            return key
    return next(reversed(weights_dict))


def weighted_choice_from_pairs(rng: random.Random, pairs: Sequence[Tuple[str, float]]) -> str:
    total = sum(w for _, w in pairs if w > 0)
    if total <= 0:
        return pairs[0][0]
    x = rng.random() * total
    cumulative = 0.0
    for key, weight in pairs:
        if weight <= 0:
            continue
        cumulative += weight
        if x <= cumulative:
            return key
    return pairs[-1][0]


def bernoulli(rng: random.Random, p: float) -> bool:
    return rng.random() < p


def choice(rng: random.Random, items: Sequence[str]) -> str:
    return items[rng.randrange(len(items))]


def flatten_mistakes() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    for category, subs in MISTAKE_POOLS.items():
        for sub in subs:
            rows.append((category, sub))
    return rows


ALL_SUB_MISTAKES = flatten_mistakes()
SUB_TO_CATEGORY = {sub: category for category, sub in ALL_SUB_MISTAKES}


def build_main_to_subs() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for _category, sub in ALL_SUB_MISTAKES:
        out.setdefault(SUB_TO_MAIN[sub], []).append(sub)
    return out


MAIN_TO_SUBS = build_main_to_subs()


def scenario_bias_multiplier(scenario: str, main_mistake: str) -> float:
    return SCENARIO_MAIN_BIAS.get(scenario, {}).get(main_mistake, 1.0)


def sample_sub_mistakes(rng: random.Random, k: int, scenario: str) -> List[str]:
    selected: List[str] = []
    used = set()
    while len(selected) < max(1, k):
        pairs: List[Tuple[str, float]] = []
        for category, sub in ALL_SUB_MISTAKES:
            if sub in used:
                continue
            weight = MISTAKE_CATEGORY_WEIGHTS[category] * scenario_bias_multiplier(scenario, SUB_TO_MAIN[sub])
            pairs.append((sub, weight))
        if not pairs:
            break
        sub = weighted_choice_from_pairs(rng, pairs)
        selected.append(sub)
        used.add(sub)
    return selected


def sample_distinct_main_mistakes(rng: random.Random, k: int, scenario: str) -> List[str]:
    selected: List[str] = []
    available = list(MAIN_TO_SUBS.keys())
    for _ in range(min(k, len(available))):
        pairs: List[Tuple[str, float]] = []
        for main in available:
            # Approximate base weight from all sub-mistake/category weights that map to this main.
            base = 0.0
            for sub in MAIN_TO_SUBS[main]:
                base += MISTAKE_CATEGORY_WEIGHTS[SUB_TO_CATEGORY[sub]]
            pairs.append((main, base * scenario_bias_multiplier(scenario, main)))
        main_pick = weighted_choice_from_pairs(rng, pairs)
        selected.append(main_pick)
        available.remove(main_pick)
    return selected


def sample_subs_for_selected_mains(rng: random.Random, selected_mains: List[str], scenario: str) -> List[str]:
    subs: List[str] = []
    used = set()
    for main in selected_mains:
        candidates = [s for s in MAIN_TO_SUBS[main] if s not in used]
        pairs: List[Tuple[str, float]] = []
        for sub in candidates:
            weight = MISTAKE_CATEGORY_WEIGHTS[SUB_TO_CATEGORY[sub]] * scenario_bias_multiplier(
                scenario, main
            )
            pairs.append((sub, weight))
        if not pairs:
            continue
        pick = weighted_choice_from_pairs(rng, pairs)
        subs.append(pick)
        used.add(pick)
    return subs


def unique_extend_main_mistakes(
    rng: random.Random, selected_sub: List[str], target_k: int, scenario: str
) -> Tuple[List[str], List[str]]:
    target_k = max(1, min(3, target_k))
    sub_list = list(selected_sub)
    used = set(sub_list)
    for _ in range(100):
        ordered_mains: List[str] = []
        seen_mains = set()
        for sub in sub_list:
            main = SUB_TO_MAIN[sub]
            if main not in seen_mains:
                ordered_mains.append(main)
                seen_mains.add(main)
        if len(ordered_mains) >= target_k:
            keep_subs: List[str] = []
            seen = set()
            for sub in sub_list:
                main = SUB_TO_MAIN[sub]
                if main in seen:
                    continue
                keep_subs.append(sub)
                seen.add(main)
                if len(keep_subs) == target_k:
                    break
            return keep_subs, [SUB_TO_MAIN[s] for s in keep_subs]
        extra = sample_sub_mistakes(rng, 1, scenario)[0]
        if extra in used:
            continue
        sub_list.append(extra)
        used.add(extra)
    dedup_subs: List[str] = []
    seen = set()
    for sub in sub_list:
        main = SUB_TO_MAIN[sub]
        if main in seen:
            continue
        dedup_subs.append(sub)
        seen.add(main)
        if len(dedup_subs) == target_k:
            break
    return dedup_subs, [SUB_TO_MAIN[s] for s in dedup_subs]


def sample_mistakes_bundle(
    rng: random.Random, spec: Dict[str, Any]
) -> Tuple[bool, List[str], List[str], int]:
    if spec.get("outcome") == "not_resolved":
        mistakes_present = True
    else:
        mistakes_present = bernoulli(rng, MISTAKES_PRESENT_IF_NOT_NOT_RESOLVED)
    if not mistakes_present:
        return False, [], [], 0
    if spec.get("complexity") == "low":
        k = 1
    else:
        k = min(3, int(weighted_choice(rng, NUM_MISTAKES_IF_NON_LOW)))
    selected_mains = sample_distinct_main_mistakes(rng, k, spec["scenario"])
    selected_subs = sample_subs_for_selected_mains(rng, selected_mains, spec["scenario"])
    # Fallback if any main failed to receive a sub due to edge-case collisions.
    sub, main = unique_extend_main_mistakes(rng, selected_subs, k, spec["scenario"])
    return True, sub, main, len(main)


def resample_mistakes_only(rng: random.Random, spec: Dict[str, Any]) -> Dict[str, Any]:
    updated = dict(spec)
    present, subs, mains, num = sample_mistakes_bundle(rng, updated)
    updated["mistakes_present"] = present
    updated["agent_mistakes_sub"] = subs
    updated["agent_mistakes_main"] = mains
    updated["num_mistakes"] = num
    return updated


def apply_constraints_and_fix(rng: random.Random, spec: Dict[str, Any]) -> Dict[str, Any]:
    fixed = dict(spec)
    if fixed["hidden_dissatisfaction"] and fixed["outcome"] not in {"resolved", "escalated"}:
        fixed["hidden_dissatisfaction"] = False
    for _ in range(20):
        mains = fixed["agent_mistakes_main"]
        ok = True
        if fixed["outcome"] == "resolved" and "no_resolution" in mains:
            ok = False
        if fixed["conflict_level"] == "low" and "rude_tone" in mains:
            ok = False
        if fixed["outcome"] == "not_resolved" and not ({"no_resolution", "ignored_question"} & set(mains)):
            ok = False
        if fixed["complexity"] == "low" and len(mains) > 1:
            ok = False
        if fixed["mistakes_present"] and not mains:
            ok = False
        if (not fixed["mistakes_present"]) and mains:
            ok = False
        if ok:
            fixed["num_mistakes"] = len(mains)
            return fixed
        fixed = resample_mistakes_only(rng, fixed)
    fixed["num_mistakes"] = len(fixed["agent_mistakes_main"])
    return fixed


def derive_satisfaction(outcome: str, hidden: bool, main_mistakes: List[str]) -> str:
    if outcome == "resolved":
        satisfaction = "satisfied"
    elif outcome == "escalated":
        satisfaction = "neutral"
    else:
        satisfaction = "unsatisfied"
    has_major = any(m in MAJOR_MISTAKES for m in main_mistakes)
    if has_major:
        if outcome == "resolved":
            satisfaction = "neutral"
        else:
            satisfaction = "unsatisfied"
    if hidden:
        if outcome == "resolved":
            satisfaction = "neutral"
        else:
            satisfaction = "unsatisfied"
    return satisfaction


def derive_quality_score(
    outcome: str, hidden: bool, conflict_level: str, main_mistakes: List[str], satisfaction: str
) -> int:
    base = {"resolved": 5, "escalated": 3, "not_resolved": 2}[outcome]
    penalties = {
        "rude_tone": 2,
        "incorrect_info": 2,
        "no_resolution": 2,
        "ignored_question": 1,
        "unnecessary_escalation": 1,
    }
    score = base
    for m in set(main_mistakes):
        score -= penalties.get(m, 0)
    if hidden:
        score -= 1
    if conflict_level == "high" and ({"rude_tone", "ignored_question"} & set(main_mistakes)):
        score -= 1
    score = max(1, min(5, score))
    if satisfaction == "satisfied":
        score = max(score, 4)
    if satisfaction == "unsatisfied":
        score = min(score, 2)
    return score


def sample_generation_spec(rng: random.Random, dialogue_id: str) -> Dict[str, Any]:
    scenario = weighted_choice(rng, DISTR["scenario"])
    sub_scenario = choice(rng, SUB_SCENARIOS[scenario])
    complexity = weighted_choice(rng, DISTR["complexity"])
    outcome = weighted_choice(rng, DISTR["outcome"])
    conflict_level = weighted_choice(rng, DISTR["conflict_level"])
    agent_tone = weighted_choice(rng, DISTR["agent_tone"])
    spec: Dict[str, Any] = {
        "dialogue_id": dialogue_id,
        "scenario": scenario,
        "sub_scenario": sub_scenario,
        "complexity": complexity,
        "outcome": outcome,
        "conflict_level": conflict_level,
        "agent_tone": agent_tone,
        "hidden_dissatisfaction": False,
        "mistakes_present": False,
        "num_mistakes": 0,
        "agent_mistakes_sub": [],
        "agent_mistakes_main": [],
        "length_bounds": list(DIALOGUE_LENGTH_BOUNDS[complexity]),
        "length_target": dialogue_message_count(rng, complexity, False),
    }
    present, subs, mains, num = sample_mistakes_bundle(rng, spec)
    spec["mistakes_present"] = present
    spec["agent_mistakes_sub"] = subs
    spec["agent_mistakes_main"] = mains
    spec["num_mistakes"] = num
    spec["hidden_dissatisfaction"] = outcome == "resolved" and bernoulli(
        rng, HIDDEN_DISSATISFACTION_IF_RESOLVED
    )
    spec["length_target"] = dialogue_message_count(rng, complexity, spec["hidden_dissatisfaction"])
    spec = apply_constraints_and_fix(rng, spec)
    satisfaction = derive_satisfaction(
        spec["outcome"], spec["hidden_dissatisfaction"], spec["agent_mistakes_main"]
    )
    quality_score = derive_quality_score(
        spec["outcome"],
        spec["hidden_dissatisfaction"],
        spec["conflict_level"],
        spec["agent_mistakes_main"],
        satisfaction,
    )
    spec["ground_truth"] = {
        "intent": spec["scenario"],
        "satisfaction": satisfaction,
        "hidden_dissatisfaction": spec["hidden_dissatisfaction"],
        "quality_score": quality_score,
        "agent_mistakes_main": list(spec["agent_mistakes_main"]),
    }
    return spec


def build_tags(spec: Dict[str, Any]) -> List[str]:
    tags: List[str] = []
    if spec["hidden_dissatisfaction"]:
        tags.append("hidden_dissatisfaction")
    if spec["mistakes_present"]:
        tags.append("agent_mistake_present")
    if spec["conflict_level"] != "low":
        tags.append("conflict")
    return tags


def dialogue_message_count(rng: random.Random, complexity: str, hidden: bool) -> int:
    lo, hi = DIALOGUE_LENGTH_BOUNDS[complexity]
    counts = list(range(lo, hi + 1))
    if hidden:
        odd_counts = [n for n in counts if n % 2 == 1]
        if odd_counts:
            counts = odd_counts
    return choice(rng, counts)


def build_user_prompt(spec: Dict[str, Any]) -> str:
    return (
        "Generate one dialogue JSON for this spec.\n"
        f"- scenario: {spec['scenario']}\n"
        f"- sub_scenario: {spec['sub_scenario']}\n"
        f"- complexity: {spec['complexity']}\n"
        f"- outcome: {spec['outcome']}\n"
        f"- conflict_level: {spec['conflict_level']}\n"
        f"- agent_tone: {spec['agent_tone']}\n"
        f"- hidden_dissatisfaction: {str(spec['hidden_dissatisfaction']).lower()}\n"
        f"- mistakes_present: {str(spec['mistakes_present']).lower()}\n"
        f"- agent_mistakes_sub: {spec['agent_mistakes_sub']}\n"
        f"- agent_mistakes_main: {spec['agent_mistakes_main']}\n"
        f"- target_message_count: {spec['length_target']}\n"
        "Behavior constraints (mandatory):\n"
        f"- EXACT message count required: {spec['length_target']}.\n"
        f"- Let N={spec['length_target']}. Internally plan turn indices 1..N, "
        "then output exactly N messages.\n"
        "- Respect outcome and conflict level in actual conversation flow.\n"
        "- Keep strict role alternation starting with client.\n"
        "- If hidden_dissatisfaction=true, make final client line neutral-positive.\n"
        "- If mistakes_present=true, reflect listed mistakes naturally in agent replies.\n"
        "- If mistakes_present=false, avoid mistake-like behavior.\n"
        "- Keep text concise and realistic for support chat.\n"
        "Output now as JSON only.\n"
    )


def generate_dummy_messages(spec: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {"role": "client" if i % 2 == 0 else "agent", "text": "dummy"}
        for i in range(spec["length_target"])
    ]


def generate_messages_from_spec(
    llm: ChatGPTWrapper, spec: Dict[str, Any], temperature: float = 0.0
) -> List[Dict[str, str]]:
    model = llm.ask_structured(
        system_prompt=GENERATION_SYSTEM_PROMPT,
        user_prompt=build_user_prompt(spec),
        response_model=DialogueJSONModel,
        temperature=temperature,
    )
    return [{"role": m.role, "text": m.text} for m in model.messages]


def validate_messages(messages: Any, min_count: int) -> List[str]:
    """Reasons to reject a dialogue, empty if it is valid. More messages than asked are accepted."""
    if not isinstance(messages, list):
        return ["messages_not_list"]
    if not messages:
        return ["messages_empty"]
    reasons: List[str] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            reasons.append(f"bad_item_{i}")
            continue
        if m.get("role") not in {"client", "agent"}:
            reasons.append(f"bad_role_{i}")
        if not str(m.get("text", "")).strip():
            reasons.append(f"empty_text_{i}")
    if reasons:
        return reasons
    if messages[0]["role"] != "client":
        reasons.append("first_not_client")
    for previous, current in zip(messages, messages[1:]):
        if previous["role"] == current["role"]:
            reasons.append(f"two_{current['role']}s_in_row")
    if len(messages) < min_count:
        reasons.append("too_short")
    return reasons


def assemble_record(spec: Dict[str, Any], messages: List[Dict[str, str]]) -> Dict[str, Any]:
    return {
        "dialogue_id": spec["dialogue_id"],
        "scenario": spec["scenario"],
        "sub_scenario": spec["sub_scenario"],
        "complexity": spec["complexity"],
        "tags": build_tags(spec),
        "messages": messages,
        "generation_spec": {
            "dialogue_id": spec["dialogue_id"],
            "scenario": spec["scenario"],
            "sub_scenario": spec["sub_scenario"],
            "complexity": spec["complexity"],
            "outcome": spec["outcome"],
            "conflict_level": spec["conflict_level"],
            "mistakes_present": spec["mistakes_present"],
            "num_mistakes": spec["num_mistakes"],
            "agent_mistakes_sub": list(spec["agent_mistakes_sub"]),
            "agent_mistakes_main": list(spec["agent_mistakes_main"]),
            "hidden_dissatisfaction": spec["hidden_dissatisfaction"],
            "agent_tone": spec["agent_tone"],
            "length_bounds": list(spec["length_bounds"]),
            "length_target": spec["length_target"],
        },
        "ground_truth": {
            **spec["ground_truth"],
            "agent_mistakes": list(spec["ground_truth"]["agent_mistakes_main"]),
        },
    }


def build_manifest(
    seed: int,
    n_requested: int,
    n_generated: int,
    out_path: str,
    manifest_path: str,
    observed_stats: Dict[str, Any],
    generation_mode: str,
    model_name: str,
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "distributions": DISTR,
        "n_records_requested": n_requested,
        "n_records_generated": n_generated,
        "dialogue_length_bounds": DIALOGUE_LENGTH_BOUNDS,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": {"dataset_jsonl": out_path, "manifest_json": manifest_path},
        "observed_stats": observed_stats,
        "notes": {
            "language": "english",
            "retry_policy": "retry_on_validator_fail_with_fixed_spec",
            "validator": "role_format_turntaking_length",
            "deterministic_sampling": True,
            "generation_mode": generation_mode,
            "llm_model": model_name,
            "structured_output": True,
            "schema_validation": "pydantic",
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic support dialogues.")
    parser.add_argument("--n", type=int, default=500, help="Number of dialogues.")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the spec sampling.")
    parser.add_argument("--out", type=Path, default=Path("datasets/dataset.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("results/generation/manifest.json"))
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace the dataset file if it exists."
    )
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per rejected dialogue.")
    parser.add_argument(
        "--dummy_text", action="store_true", help='No API calls: write "dummy" as every message.'
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or "gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="Exit with 0 even if fewer dialogues than requested were generated.",
    )
    args = parser.parse_args(argv)
    if args.n <= 0:
        parser.error("--n must be greater than 0")
    if args.max_retries < 0:
        parser.error("--max_retries must not be negative")
    if args.out.exists() and not args.overwrite:
        parser.error(f"{args.out} exists; use another --out or add --overwrite")
    return args


def init_observed_stats() -> Dict[str, Any]:
    return {
        "scenario": {},
        "complexity": {},
        "outcome": {},
        "conflict_level": {},
        "mistakes_present": {"true": 0, "false": 0},
        "num_mistakes": {},
        "hidden_dissatisfaction": {"true": 0, "false": 0},
        "satisfaction": {},
        "quality_score": {},
    }


def bump(counter: Dict[str, int], key: Any) -> None:
    k = str(key)
    counter[k] = counter.get(k, 0) + 1


def update_observed_stats(stats: Dict[str, Any], spec: Dict[str, Any]) -> None:
    bump(stats["scenario"], spec["scenario"])
    bump(stats["complexity"], spec["complexity"])
    bump(stats["outcome"], spec["outcome"])
    bump(stats["conflict_level"], spec["conflict_level"])
    bump(stats["mistakes_present"], str(spec["mistakes_present"]).lower())
    bump(stats["num_mistakes"], spec["num_mistakes"])
    bump(stats["hidden_dissatisfaction"], str(spec["hidden_dissatisfaction"]).lower())
    bump(stats["satisfaction"], spec["ground_truth"]["satisfaction"])
    bump(stats["quality_score"], spec["ground_truth"]["quality_score"])


def generate_valid_messages(
    llm: ChatGPTWrapper | None, spec: Dict[str, Any], max_retries: int, temperature: float
) -> Tuple[List[Dict[str, str]] | None, List[str]]:
    """Messages for a spec, or None with the reasons of the last rejected attempt."""
    if llm is None:
        return generate_dummy_messages(spec), []
    reasons: List[str] = []
    for _ in range(max_retries + 1):
        try:
            messages = generate_messages_from_spec(llm, spec, temperature)
        except FATAL_API_ERRORS:
            raise
        except Exception as exc:  # recorded in the manifest; the other dialogues go on
            reasons = [f"llm_error:{type(exc).__name__}"]
            continue
        reasons = validate_messages(messages, min_count=spec["length_target"])
        if not reasons:
            return messages, []
    return None, reasons


def generate_dataset(args: argparse.Namespace, llm: ChatGPTWrapper | None) -> Dict[str, Any]:
    """Write the dataset line by line, then the manifest. `llm=None` writes dummy text."""
    rng = make_rng(args.seed)
    n_generated = 0
    failed: List[Dict[str, Any]] = []
    observed_stats = init_observed_stats()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for i in range(args.n):
            spec = sample_generation_spec(rng, f"dlg_{i:06d}")
            messages, reasons = generate_valid_messages(llm, spec, args.max_retries, args.temperature)
            if messages is None:
                failed.append({"dialogue_id": spec["dialogue_id"], "reasons": reasons})
                print(f"[{i + 1}/{args.n}] {spec['dialogue_id']} failed: {', '.join(reasons)}")
                continue
            out.write(json.dumps(assemble_record(spec, messages), ensure_ascii=False) + "\n")
            out.flush()
            n_generated += 1
            update_observed_stats(observed_stats, spec)
            print(f"[{i + 1}/{args.n}] {spec['dialogue_id']} {spec['sub_scenario']}")

    manifest = build_manifest(
        args.seed,
        args.n,
        n_generated,
        args.out.as_posix(),
        args.manifest.as_posix(),
        observed_stats,
        generation_mode="dummy" if llm is None else "llm_chatgpt",
        model_name="none" if llm is None else args.model,
    )
    if failed:
        manifest["failed_records"] = failed
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    if not args.dummy_text and not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY in .env or in the environment, or use --dummy_text.", file=sys.stderr)
        return 2
    llm = None if args.dummy_text else ChatGPTWrapper(model_name=args.model)
    try:
        manifest = generate_dataset(args, llm)
    except FATAL_API_ERRORS as exc:
        print(f"Stopped: {exc}\nDialogues so far are in {args.out}.", file=sys.stderr)
        return 1
    generated = manifest["n_records_generated"]
    note = ' Every message is the word "dummy": no model was called.' if args.dummy_text else ""
    print(f"[DONE] {generated}/{args.n} dialogues in {args.out}, manifest in {args.manifest}.{note}")
    return 1 if generated < args.n and not args.allow_partial else 0


if __name__ == "__main__":
    raise SystemExit(main())
