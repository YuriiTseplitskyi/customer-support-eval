from typing import Dict, List

from pydantic import BaseModel, Field

from shared.prompts import MISTAKES_SYSTEM_PROMPT

from .common import AllowedMistake
from .engine import CouncilEngineAsync


class DetectedMistake(BaseModel):
    mistake: AllowedMistake
    reason: str = Field(min_length=1, max_length=500)
    evidence_turns: List[int] = Field(default_factory=list)


class UnifiedMistakesOutput(BaseModel):
    detected_mistakes: List[DetectedMistake] = Field(default_factory=list)


class MistakeFinalOutput(BaseModel):
    agent_mistakes: List[AllowedMistake]
    mistake_reasons: Dict[str, str]
    evidence: Dict[AllowedMistake, List[int]]
    rejected: Dict[str, str] = Field(default_factory=dict)


class AgentMistakeDetectorAsync:
    """One detector call; detections without evidence in the transcript are dropped."""

    def __init__(self, engine: CouncilEngineAsync):
        self.engine = engine

    async def evaluate(self, transcript: str, turn_count: int) -> MistakeFinalOutput:
        prompt = f"{MISTAKES_SYSTEM_PROMPT}\n\nTranscript:\n{transcript}".strip()
        parsed = await self.engine.generate_structured(
            prompt, UnifiedMistakesOutput, max_output_tokens=600
        )

        reasons: Dict[str, str] = {}
        evidence: Dict[AllowedMistake, List[int]] = {}
        rejected: Dict[str, str] = {}

        for det in parsed.detected_mistakes:
            turns = {i for i in det.evidence_turns if 0 <= i < turn_count}
            if not turns:
                rejected[det.mistake] = "Rejected: no evidence turn exists in the transcript."
                continue
            # The model may list one mistake twice: keep it once, with the evidence of both.
            reasons.setdefault(det.mistake, det.reason)
            evidence[det.mistake] = sorted(turns | set(evidence.get(det.mistake, [])))

        return MistakeFinalOutput(
            agent_mistakes=sorted(evidence),
            mistake_reasons=reasons,
            evidence=evidence,
            rejected={m: why for m, why in rejected.items() if m not in evidence},
        )
