import asyncio
import json

import pytest
from fakes import FakeEngine, fake_openai_client
from openai import AuthenticationError, InternalServerError
from pydantic import BaseModel, ValidationError

from analyze import run as ana
from analyze.dataset import dialogue_hash, extract_turns, load_dataset, normalize_role, record_label
from analyze.llm_council import ChatEvaluatorAsync, CouncilEngineAsync
from analyze.llm_council.engine import EmptyModelOutput, ModelRefusal
from analyze.llm_council.quality import QualityAggregatorOutput

TURNS = [{"role": "CLIENT", "text": "It crashes"}, {"role": "AGENT", "text": "Reinstall it"}]
RECORDS = [
    {"dialogue_id": f"dlg_{i}", "messages": [{"role": "client", "text": f"help {i}"}]} for i in range(3)
]


def evaluate(engine):
    return asyncio.run(ChatEvaluatorAsync(engine).evaluate_async(TURNS))


# Dataset


@pytest.mark.parametrize(
    ("role", "expected"),
    [("client", "CLIENT"), (" User ", "CLIENT"), ("customer", "CLIENT"), ("assistant", "AGENT"),
     ("support", "AGENT"), ("system", "SYSTEM"), (None, "")],
)  # fmt: skip
def test_normalize_role(role, expected):
    assert normalize_role(role) == expected


def test_load_dataset_formats(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"id": 1}\n\n{"id": "x\u2028y"}\n', encoding="utf-8")
    (tmp_path / "b.json").write_text('{"id": 1}', encoding="utf-8")
    (tmp_path / "c.json").write_text('[{"id": 1}, {"id": 2}]', encoding="utf-8")
    assert [len(load_dataset(p)) for p in sorted(tmp_path.iterdir())] == [2, 1, 2]


def test_load_dataset_errors_name_the_place(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"id": 1}\n{oops\n', encoding="utf-8")
    (tmp_path / "b.json").write_text("3", encoding="utf-8")
    with pytest.raises(ValueError, match="a.jsonl:2"):
        load_dataset(tmp_path / "a.jsonl")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset(tmp_path / "b.json")


def test_extract_turns_skips_unusable_items():
    items = [{"role": "user", "text": " a "}, {"role": "system", "text": "b"}, {"role": "agent"}, 5]
    assert extract_turns({"turns": items}) == [{"role": "CLIENT", "text": "a"}]
    assert extract_turns({"messages": items}) == extract_turns({"turns": items})
    assert extract_turns({}) == []


def test_record_label_and_hash():
    assert record_label({"id": 5}, 0) == "5"
    assert record_label({"dialogue_id": "d"}, 0) == "d"
    assert record_label({}, 4) == "row-4"
    assert dialogue_hash(TURNS) == dialogue_hash([dict(t) for t in TURNS])
    assert dialogue_hash(TURNS) != dialogue_hash(TURNS[:1])


# Councils


def test_council_makes_13_calls_and_aggregators_see_the_judges():
    engine = FakeEngine()
    result = evaluate(engine)
    assert len(engine.calls) == 13
    prompts = {model.__name__: prompt for model, prompt in engine.calls}
    assert '"blocker": "vote_blocker"' in prompts["IntentAggregatorOutput"]
    assert "seen by professional_communication" in prompts["QualityAggregatorOutput"]
    assert "seen by friction_effort" in prompts["SatisfactionFinalOutput"]
    assert "[1] AGENT: Reinstall it" in prompts["UnifiedMistakesOutput"]
    assert result["intent"]["intent"] == "app_crash"
    assert len(result["intent"]["judge_votes"]) == 4


def test_quality_evidence_is_merged_and_adds_its_mistakes():
    aggregate = FakeEngine.default(QualityAggregatorOutput, "")
    aggregate["agent_mistakes"] = ["rude_tone"]
    aggregate["evidence"] = [
        {"mistake": "no_resolution", "evidence_turns": [3, 1]},
        {"mistake": "no_resolution", "evidence_turns": [1, 0]},
    ]
    quality = evaluate(FakeEngine(QualityAggregatorOutput=aggregate))["quality"]
    assert quality["evidence"] == {"no_resolution": [0, 1, 3]}
    assert quality["agent_mistakes"] == ["no_resolution", "rude_tone"]


def test_quality_rejects_an_answer_from_the_wrong_reviewer():
    wrong = {"reviewer": "correctness", "quality_score": 4, "reason": "r"}
    with pytest.raises(ValueError, match="Reviewer mismatch"):
        evaluate(FakeEngine(QualityReviewerOutput=wrong))


def test_mistakes_are_merged_and_need_an_existing_turn():
    detected = [
        {"mistake": "no_resolution", "reason": "first", "evidence_turns": [1]},
        {"mistake": "no_resolution", "reason": "second", "evidence_turns": [0, 9]},
        {"mistake": "no_resolution", "reason": "third", "evidence_turns": []},
        {"mistake": "rude_tone", "reason": "r", "evidence_turns": []},
        {"mistake": "incorrect_info", "reason": "r", "evidence_turns": [2, -1]},
    ]
    mistakes = evaluate(FakeEngine(UnifiedMistakesOutput={"detected_mistakes": detected}))["mistakes"]
    assert mistakes["agent_mistakes"] == ["no_resolution"]
    assert mistakes["mistake_reasons"] == {"no_resolution": "first"}
    assert mistakes["evidence"] == {"no_resolution": [0, 1]}
    assert set(mistakes["rejected"]) == {"rude_tone", "incorrect_info"}


# Engine: the real SDK over a fake transport


class Answer(BaseModel):
    value: int


def ask(*replies):
    client, requests = fake_openai_client(replies)
    engine = CouncilEngineAsync("m", client=client)
    try:
        return asyncio.run(engine.generate_structured("p", Answer)), requests
    except Exception as exc:
        return exc, requests


def test_engine_retries_only_answers_that_do_not_fit_the_schema():
    good, bad = (200, {"content": '{"value": 3}'}), (200, {"content": '{"value": "x"}'})
    answer, requests = ask(bad, good)
    assert (answer, len(requests)) == (Answer(value=3), 2)
    assert (requests[0]["model"], requests[0]["temperature"]) == ("m", 0.0)

    error, requests = ask(bad)
    assert isinstance(error, ValidationError) and len(requests) == 3
    error, requests = ask((200, {"content": None}))
    assert isinstance(error, EmptyModelOutput) and len(requests) == 3


@pytest.mark.parametrize(
    ("reply", "error_type"),
    [
        ((200, {"content": None, "refusal": "no"}), ModelRefusal),
        ((401, None), AuthenticationError),
        ((500, None), InternalServerError),  # retried by the SDK, whose retries are off in this test
    ],
)
def test_engine_does_not_repeat_other_errors(reply, error_type):
    error, requests = ask(reply)
    assert isinstance(error, error_type) and len(requests) == 1


# Command line


def run_cli(engine, *argv):
    return asyncio.run(ana.run(ana.parse_args(list(argv)), ChatEvaluatorAsync(engine)))


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_writes_one_row_per_dialogue(write_jsonl, tmp_path):
    dataset, out = write_jsonl("d.jsonl", RECORDS), tmp_path / "new" / "out.jsonl"
    assert run_cli(FakeEngine(), "--dataset", str(dataset), "--output", str(out)) == 0
    rows = read(out)
    assert [r["chat"] for r in rows] == ["dlg_0", "dlg_1", "dlg_2"]
    assert rows[0]["hidden_unsat_signals"] == ["polite_but_unresolved"]
    assert rows[0]["dialogue_hash"] == dialogue_hash(extract_turns(RECORDS[0]))
    assert run_cli(FakeEngine(), "--dataset", str(dataset), "--output", str(out), "--chat-index", "1") == 0
    assert len(read(out)) == 4
    assert run_cli(FakeEngine(), "--dataset", str(dataset), "--output", str(out), "--overwrite") == 0
    assert len(read(out)) == 3


class StopsAfter(FakeEngine):
    """Raises `error` for every dialogue after the first `n`."""

    def __init__(self, n, error):
        super().__init__()
        self.n, self.error = n, error

    async def generate_structured(self, prompt, response_model, max_output_tokens=450):
        if any(f"help {i}" in prompt for i in range(self.n, 9)):
            raise self.error
        return await super().generate_structured(prompt, response_model, max_output_tokens)


def test_results_before_a_crash_are_kept(write_jsonl, tmp_path):
    dataset, out = write_jsonl("d.jsonl", RECORDS), tmp_path / "out.jsonl"
    with pytest.raises(KeyboardInterrupt):
        run_cli(StopsAfter(2, KeyboardInterrupt()), "--dataset", str(dataset), "--output", str(out))
    assert [r["chat"] for r in read(out)] == ["dlg_0", "dlg_1"]


def test_wrong_key_stops_the_run(write_jsonl, tmp_path, capsys):
    error, _ = ask((401, None))
    dataset, out = write_jsonl("d.jsonl", RECORDS), tmp_path / "out.jsonl"
    assert run_cli(StopsAfter(1, error), "--dataset", str(dataset), "--output", str(out)) == 1
    assert len(read(out)) == 1
    assert "Stopped" in capsys.readouterr().err


def test_failed_dialogues_are_reported(write_jsonl, tmp_path, capsys):
    dataset = write_jsonl("d.jsonl", [*RECORDS, {"dialogue_id": "empty", "messages": []}])
    argv = ["--dataset", str(dataset), "--output", str(tmp_path / "out.jsonl")]
    assert run_cli(StopsAfter(1, ValueError("bad answer")), *argv) == 0
    printed = capsys.readouterr().out
    assert "analyzed=1 errors=3" in printed
    assert "dlg_1: ValueError: bad answer" in printed and "empty: no valid turns" in printed
    assert run_cli(StopsAfter(1, ValueError("bad")), *argv, "--strict") == 1
    assert run_cli(StopsAfter(0, ValueError("bad")), *argv) == 1  # nothing was scored


def test_limit_also_counts_failed_dialogues(write_jsonl, tmp_path, capsys):
    argv = ["--dataset", str(write_jsonl("d.jsonl", RECORDS)), "--output", str(tmp_path / "o.jsonl")]
    run_cli(StopsAfter(0, ValueError("bad")), *argv, "--limit", "2")
    assert "analyzed=0 errors=2" in capsys.readouterr().out


def test_chat_index_out_of_range(write_jsonl, tmp_path, capsys):
    argv = ["--dataset", str(write_jsonl("d.jsonl", RECORDS)), "--output", str(tmp_path / "o.jsonl")]
    assert run_cli(FakeEngine(), *argv, "--chat-index", "3") == 1
    assert "outside 0..2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--all-datasets", "--dataset", "x"],
        ["--all-datasets", "--chat-index", "1"],
        ["--all-datasets", "--limit", "1", "--random-sample"],
        ["--all-datasets", "--limit", "0"],
        ["--all-datasets", "--random-sample", "-1"],
        ["--dataset", "missing.jsonl"],
    ],
)
def test_analyze_argument_errors(argv):
    with pytest.raises(SystemExit) as exc:
        ana.main(argv)
    assert exc.value.code == 2


def test_analyze_without_a_key(write_jsonl, capsys):
    assert ana.main(["--dataset", str(write_jsonl("d.jsonl", RECORDS))]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
