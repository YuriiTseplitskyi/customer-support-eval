import pytest
from conftest import ROOT

from analyze.dataset import dialogue_hash, extract_turns
from analyze.score import main, match_rows, parse_mistakes, score_pairs


def record(chat, satisfaction, quality, mistakes=(), hidden=False):
    return {
        "dialogue_id": chat,
        "messages": [{"role": "client", "text": chat}],
        "ground_truth": {
            "intent": "technical_issue",
            "satisfaction": satisfaction,
            "quality_score": quality,
            "hidden_dissatisfaction": hidden,
            "agent_mistakes_main": list(mistakes),
        },
    }


def result(chat, satisfaction, quality, mistakes="-", **extra):
    return {
        "dataset": "d.jsonl",
        "chat": chat,
        "intent": "app_crash",
        "satisfaction": satisfaction,
        "quality_score": quality,
        "mistakes": mistakes,
        **extra,
    }


DATASET = [
    record("a", "satisfied", 5),
    record("b", "unsatisfied", 1, ["rude_tone", "no_resolution"], hidden=True),
    record("c", "unsatisfied", 2, ["no_resolution"]),
    record("d", "neutral", 4),
]
ANALYSIS = [
    result("a", "satisfied", 5, hidden_unsat_signals=[]),
    result("b", "neutral", 4, "no_resolution", hidden_unsat_signals=["abandonment"]),
    result("c", "unsatisfied", 3),
    result("d", "neutral", 4, "incorrect_info", hidden_unsat_signals=["repeat_request"]),
]


def test_scores():
    s = score_pairs(match_rows(ANALYSIS, DATASET, "d.jsonl"))
    assert s["n"] == 4
    assert s["satisfaction"] == {"correct": 3, "constant": "unsatisfied", "constant_correct": 2}
    assert (s["quality"]["exact"], s["quality"]["within_1"], s["quality"]["mae"]) == (2, 3, 1.0)
    assert s["quality"]["constant"] == 2
    assert s["any_mistake"] == {"expected": 2, "found": 2, "hits": 1}
    assert s["mistake_types"] == {
        "incorrect_info": {"expected": 0, "found": 1, "hits": 0},
        "no_resolution": {"expected": 2, "found": 1, "hits": 1},
        "rude_tone": {"expected": 1, "found": 0, "hits": 0},
    }
    assert s["hidden"] == {"n": 3, "expected": 1, "found": 2, "hits": 1}


def test_parse_mistakes():
    assert parse_mistakes("-") == set()
    assert parse_mistakes("a, b") == {"a", "b"}


def test_changed_dialogue_text_is_noticed():
    same = dialogue_hash(extract_turns(DATASET[0]))
    rows = [
        result("a", "satisfied", 5, dialogue_hash=same),
        result("b", "neutral", 4, dialogue_hash="other"),
        result("c", "neutral", 4),
    ]
    s = score_pairs(match_rows(rows, DATASET, "d.jsonl"))
    assert (s["text_changed"], s["text_unknown"]) == (1, 1)


def test_rows_of_other_datasets_are_ignored():
    other = {**result("a", "neutral", 1), "dataset": "other.jsonl"}
    assert len(match_rows([other, *ANALYSIS], DATASET, "d.jsonl")) == 4


@pytest.mark.parametrize(
    ("analysis", "dataset", "message"),
    [
        ([ANALYSIS[0]] * 2, DATASET, "twice in the analysis"),
        (ANALYSIS, [DATASET[0]] * 2, "twice in the dataset"),
        ([result("z", "neutral", 3)], DATASET, "not in the dataset"),
        ([result("a", "happy", 3)], DATASET, "unknown satisfaction"),
        ([result("a", "neutral", 3)], [{"dialogue_id": "a"}], "no ground_truth"),
        ([], DATASET, "no results"),
    ],
)
def test_input_that_cannot_be_scored(analysis, dataset, message):
    with pytest.raises(ValueError, match=message):
        match_rows(analysis, dataset, "d.jsonl")


def test_errors_reach_the_exit_code(write_jsonl, capsys):
    dataset, empty = write_jsonl("d.jsonl", DATASET), write_jsonl("a.jsonl", [])
    assert main(["--analysis", str(empty), "--dataset", str(dataset)]) == 1
    broken = write_jsonl("b.jsonl", [{"dataset": "d.jsonl"}])
    assert main(["--analysis", str(broken), "--dataset", str(dataset)]) == 1
    assert "no field 'chat'" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["--analysis", "missing.jsonl", "--dataset", str(dataset)])
    assert exc.value.code == 2


def test_bundled_sample_gives_the_numbers_of_the_readme(capsys):
    analysis = ROOT / "results" / "analysis" / "sample_10.jsonl"
    dataset = ROOT / "datasets" / "sample_10.jsonl"
    assert main(["--analysis", str(analysis), "--dataset", str(dataset), "--details"]) == 0
    report = " ".join(capsys.readouterr().out.split())
    for part in (
        "satisfaction accuracy 7/10 = 0.70 6/10 = 0.60 (always neutral)",
        "quality score exact 5/10 = 0.50 4/10 = 0.40 (always 4)",
        "quality score within 1 10/10 = 1.00 10/10 = 1.00 (always 4)",
        "quality score mean abs. error 0.50 0.60 (always 4)",
        "any mistake 0 5 0/5 = 0.00 n/a (0 cases)",
        "intent: not scored",
        "10 of 10 results have no dialogue_hash",
    ):
        assert part in report
