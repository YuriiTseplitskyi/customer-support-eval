"""Offline stand-ins used only by the tests. They return canned answers and judge nothing."""

import json

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from analyze.llm_council.intent import IntentAggregatorOutput, IntentJudgeOutput
from analyze.llm_council.mistakes import UnifiedMistakesOutput
from analyze.llm_council.quality import QualityAggregatorOutput, QualityReviewerOutput
from analyze.llm_council.satisfaction import SatisfactionFinalOutput, SatisfactionReviewerOutput


class FakeEngine:
    """Replaces CouncilEngineAsync: picks a canned answer by the response model of the call."""

    def __init__(self, **overrides):
        self.calls = []
        self.overrides = overrides

    async def generate_structured(self, prompt, response_model, max_output_tokens=450):
        self.calls.append((response_model, prompt))
        name = response_model.__name__
        if name in self.overrides:
            answer = self.overrides[name]
            if isinstance(answer, Exception):
                raise answer
            return response_model.model_validate(answer)
        return response_model.model_validate(self.default(response_model, prompt))

    @staticmethod
    def default(model, prompt):
        if model is IntentJudgeOutput:
            judges = ("problem_statement", "action_request", "blocker", "evidence_only")
            judge = next(j for j in judges if f"- `judge`: {j}" in prompt)
            return {"judge": judge, "intent": f"vote_{judge}", "reason": "r", "evidence_turns": [0]}
        if model is IntentAggregatorOutput:
            return {"intent": "app_crash", "reason": "r", "evidence_turns": [0]}
        if model is QualityReviewerOutput:
            reviewers = ("correctness", "resolution_effectiveness", "professional_communication")
            reviewer = next(r for r in reviewers if f'"reviewer": "{r}"' in prompt)
            return {"reviewer": reviewer, "quality_score": 4, "reason": f"seen by {reviewer}"}
        if model is QualityAggregatorOutput:
            lenses = ("correctness", "resolution_effectiveness", "professional_communication")
            return {
                "quality_score": 4,
                "reason": "r",
                **{f"breakdown_{lens}": 4 for lens in lenses},
                **{f"judge_reason_{lens}": "r" for lens in lenses},
                "agent_mistakes": [],
                "evidence": [],
            }
        if model is SatisfactionReviewerOutput:
            reviewer = "sentiment_outcome" if "Reviewer A" in prompt else "friction_effort"
            return {"reviewer": reviewer, "satisfaction": "neutral", "reason": f"seen by {reviewer}"}
        if model is SatisfactionFinalOutput:
            signals = ["polite_but_unresolved"]
            return {"satisfaction": "neutral", "reason": "r", "hidden_unsat_signals": signals}
        if model is UnifiedMistakesOutput:
            return {"detected_mistakes": []}
        raise AssertionError(f"unexpected model {model}")


def fake_openai_client(replies, max_retries=0):
    """The real SDK over a fake transport. Each reply is (status, message dict)."""
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        status, message = replies[min(len(requests), len(replies)) - 1]
        if status != 200:
            return httpx2.Response(status, json={"error": {"message": "fake error"}})
        body = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}
            ],
        }
        return httpx2.Response(200, json=body)

    client = AsyncOpenAI(
        api_key="test",
        max_retries=max_retries,
        http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return client, requests
