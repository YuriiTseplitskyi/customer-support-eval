"""Reading dialogue datasets. Standard library only."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        records = []
        # Not splitlines(): it also breaks on U+2028 and similar, which JSON allows inside strings.
        for number, line in enumerate(text.split("\n"), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
        return records
    data = json.loads(text)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported JSON format in {path}")


def normalize_role(role: str) -> str:
    value = (role or "").strip().upper()
    if value in {"CLIENT", "CUSTOMER", "USER"}:
        return "CLIENT"
    if value in {"AGENT", "ASSISTANT", "SUPPORT"}:
        return "AGENT"
    return value


def extract_turns(record: Dict[str, Any]) -> List[Dict[str, str]]:
    raw_turns = record.get("turns")
    if not isinstance(raw_turns, list):
        raw_turns = record.get("messages")
    if not isinstance(raw_turns, list):
        return []

    turns: List[Dict[str, str]] = []
    for item in raw_turns:
        if not isinstance(item, dict):
            continue
        role = normalize_role(str(item.get("role", "")))
        text = str(item.get("text", "")).strip()
        if role not in {"CLIENT", "AGENT"} or not text:
            continue
        turns.append({"role": role, "text": text})
    return turns


def record_label(record: Dict[str, Any], index: int) -> str:
    return str(record.get("id") or record.get("dialogue_id") or f"row-{index}")


def dialogue_hash(turns: List[Dict[str, str]]) -> str:
    """Short fingerprint of the text the judges read, stored with every result."""
    payload = json.dumps([[t["role"], t["text"]] for t in turns], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
