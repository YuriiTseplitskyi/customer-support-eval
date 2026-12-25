import json
from types import SimpleNamespace

import httpx2
import pytest
from conftest import ROOT
from openai import AuthenticationError

from generate import run as gen
from generate.check_distributions import compare
from generate.config import DISTR, SUB_TO_MAIN


def specs(seed, n):
    rng = gen.make_rng(seed)
    return [gen.sample_generation_spec(rng, f"dlg_{i:06d}") for i in range(n)]


def test_sampling_is_deterministic_by_seed():
    assert specs(7, 50) == specs(7, 50)
    assert specs(7, 50) != specs(8, 50)


@pytest.mark.parametrize(
    ("name", "seed", "requested", "generated"),
    [("sample_10.jsonl", 43, 10, 10), ("dataset_openai_500.jsonl", 42, 500, 495)],
)
def test_bundled_labels_are_reproduced_from_the_seed(name, seed, requested, generated):
    text = (ROOT / "datasets" / name).read_text(encoding="utf-8")
    records = [json.loads(line) for line in text.split("\n") if line]
    assert len(records) == generated
    by_id = {s["dialogue_id"]: s for s in specs(seed, requested)}
    for record in records:
        expected = gen.assemble_record(by_id[record["dialogue_id"]], record["messages"])
        assert record == expected


def test_large_sample_follows_the_target_distributions():
    sample = specs(1, 4000)
    for field in ("scenario", "complexity", "outcome", "conflict_level", "agent_tone"):
        for value, target in DISTR[field].items():
            assert sum(s[field] == value for s in sample) / 4000 == pytest.approx(target, abs=0.03)
    with_mistakes = sum(s["mistakes_present"] for s in sample) / 4000
    assert with_mistakes == pytest.approx(DISTR["mistakes_present"]["true"], abs=0.03)


def test_specs_are_consistent():
    for s in specs(3, 2000):
        mains, truth = s["agent_mistakes_main"], s["ground_truth"]
        assert mains == [SUB_TO_MAIN[sub] for sub in s["agent_mistakes_sub"]]
        assert len(mains) == len(set(mains)) == s["num_mistakes"]
        assert s["mistakes_present"] == bool(mains)
        assert not (s["outcome"] == "resolved" and "no_resolution" in mains)
        assert not (s["conflict_level"] == "low" and "rude_tone" in mains)
        assert not (s["complexity"] == "low" and len(mains) > 1)
        if s["outcome"] == "not_resolved":
            assert {"no_resolution", "ignored_question"} & set(mains)
        if s["hidden_dissatisfaction"]:
            assert s["outcome"] == "resolved" and truth["satisfaction"] != "satisfied"
        assert 1 <= truth["quality_score"] <= 5


def dialogue(*roles):
    return [{"role": role, "text": "hi"} for role in roles]


@pytest.mark.parametrize(
    ("messages", "reasons"),
    [
        (dialogue("client", "agent", "client"), []),
        (dialogue("client", "agent", "client", "agent"), []),  # longer than asked is accepted
        (dialogue("client", "agent"), ["too_short"]),
        (dialogue("agent", "client", "agent"), ["first_not_client"]),
        (dialogue("client", "agent", "agent"), ["two_agents_in_row"]),
        ([{"role": "client", "text": " "}], ["empty_text_0"]),
        ([{"role": "bot", "text": "x"}], ["bad_role_0"]),
        (["x"], ["bad_item_0"]),
        ([], ["messages_empty"]),
        ("x", ["messages_not_list"]),
    ],
)
def test_validate_messages(messages, reasons):
    assert gen.validate_messages(messages, min_count=3) == reasons


def test_dummy_mode_writes_dataset_and_manifest_without_a_key(tmp_path, capsys):
    out, manifest = tmp_path / "d.jsonl", tmp_path / "m.json"
    argv = ["--n", "8", "--dummy_text", "--out", str(out), "--manifest", str(manifest)]
    assert gen.main(argv) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    assert all(len(r["messages"]) == r["generation_spec"]["length_target"] for r in rows)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    assert (meta["n_records_generated"], meta["notes"]["generation_mode"]) == (8, "dummy")
    assert "no model was called" in capsys.readouterr().out


def test_existing_dataset_is_not_overwritten_by_accident(tmp_path, capsys):
    out = tmp_path / "d.jsonl"
    out.write_text("paid data", encoding="utf-8")
    argv = ["--n", "1", "--dummy_text", "--out", str(out), "--manifest", str(tmp_path / "m.json")]
    with pytest.raises(SystemExit) as exc:
        gen.main(argv)
    assert exc.value.code == 2
    assert out.read_text(encoding="utf-8") == "paid data"
    assert gen.main([*argv, "--overwrite"]) == 0


@pytest.mark.parametrize("argv", [["--n", "0"], ["--max_retries", "-1"], ["--n", "x"]])
def test_generate_argument_errors(argv):
    with pytest.raises(SystemExit) as exc:
        gen.parse_args(argv)
    assert exc.value.code == 2


def test_generate_without_a_key_stops_before_any_file_is_written(tmp_path, capsys):
    assert gen.main(["--n", "1", "--out", str(tmp_path / "d.jsonl")]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "d.jsonl").exists()


class FakeLLM:
    """Stand-in for ChatGPTWrapper: plays back a list of answers, then repeats the last one."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def ask_structured(self, **_):
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return gen.DialogueJSONModel(messages=answer)


def generate_args(tmp_path, *extra):
    paths = ["--out", str(tmp_path / "d.jsonl"), "--manifest", str(tmp_path / "m.json")]
    return gen.parse_args(["--n", "1", *paths, *extra])


def test_short_dialogue_is_retried(tmp_path):
    good = dialogue(*["client", "agent"] * 7)
    llm = FakeLLM(dialogue("client"), good)
    manifest = gen.generate_dataset(generate_args(tmp_path), llm)
    assert (manifest["n_records_generated"], llm.calls) == (1, 2)


def test_rejected_dialogue_is_recorded_in_the_manifest(tmp_path):
    llm = FakeLLM(RuntimeError("no"))
    manifest = gen.generate_dataset(generate_args(tmp_path, "--max_retries", "2"), llm)
    assert llm.calls == 3
    assert manifest["n_records_generated"] == 0
    failed = [{"dialogue_id": "dlg_000000", "reasons": ["llm_error:RuntimeError"]}]
    assert manifest["failed_records"] == failed


def test_wrong_key_is_not_retried(tmp_path):
    response = httpx2.Response(401, request=httpx2.Request("POST", "http://test"))
    llm = FakeLLM(AuthenticationError("bad key", response=response, body=None))
    with pytest.raises(AuthenticationError):
        gen.generate_dataset(generate_args(tmp_path), llm)
    assert llm.calls == 1


def test_wrapper_reads_the_parsed_payload():
    parsed = gen.DialogueJSONModel(messages=dialogue("client", "agent"))
    message = SimpleNamespace(refusal=None, parsed=parsed)
    completion = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    completions = SimpleNamespace(parse=lambda **_: completion)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    wrapper = gen.ChatGPTWrapper("m", client=client)
    assert wrapper.ask_structured("s", "u", gen.DialogueJSONModel) is parsed
    message.refusal = "no"
    with pytest.raises(RuntimeError, match="refusal"):
        wrapper.ask_structured("s", "u", gen.DialogueJSONModel)


def test_compare_lists_unexpected_values():
    record = {"generation_spec": {**specs(1, 1)[0], "scenario": "other"}}
    rows = {(section, value): (target, actual) for section, value, target, actual in compare([record])}
    assert rows["scenario", "other"] == (0.0, 1.0)
    assert rows["scenario", "payment_issue"] == (0.25, 0.0)
