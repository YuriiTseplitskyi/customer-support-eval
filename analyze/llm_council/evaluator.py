import asyncio
from typing import Any, Dict, List

from pydantic import BaseModel

from .common import ChatTurn, normalize_chat
from .engine import CouncilEngineAsync
from .intent import IntentCouncilAsync, IntentFinalOutput
from .mistakes import AgentMistakeDetectorAsync, MistakeFinalOutput
from .quality import AgentQualityCouncilAsync, QualityFinalOutput
from .satisfaction import CustomerSatisfactionCouncilAsync, SatisfactionFinalOutput


class ChatEvaluatorOutput(BaseModel):
    intent: IntentFinalOutput
    quality: QualityFinalOutput
    satisfaction: SatisfactionFinalOutput
    mistakes: MistakeFinalOutput


class ChatEvaluatorAsync:
    def __init__(self, engine: CouncilEngineAsync):
        self.intent = IntentCouncilAsync(engine)
        self.quality = AgentQualityCouncilAsync(engine)
        self.satisfaction = CustomerSatisfactionCouncilAsync(engine)
        self.mistakes = AgentMistakeDetectorAsync(engine)

    async def evaluate_async(self, turns: List[Dict[str, str]]) -> Dict[str, Any]:
        parsed_turns = [ChatTurn.model_validate(t) for t in turns]
        transcript = normalize_chat(parsed_turns)

        intent, quality, satisfaction, mistakes = await asyncio.gather(
            self.intent.evaluate(transcript),
            self.quality.evaluate(transcript),
            self.satisfaction.evaluate(transcript),
            self.mistakes.evaluate(transcript, turn_count=len(parsed_turns)),
        )
        return ChatEvaluatorOutput(
            intent=intent, quality=quality, satisfaction=satisfaction, mistakes=mistakes
        ).model_dump()
