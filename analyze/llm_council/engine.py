from typing import Type, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt

StructuredModelT = TypeVar("StructuredModelT", bound=BaseModel)


class EmptyModelOutput(ValueError):
    """The reply holds neither a parsed payload nor a refusal."""


class ModelRefusal(RuntimeError):
    """The model declined to answer; asking again would only cost another call."""


class CouncilEngineAsync:
    """Structured-output calls to the OpenAI API.

    Two retry layers with separate jobs: the SDK retries network errors, rate limits and
    server errors with back-off, and tenacity repeats a call whose answer does not fit the schema.
    """

    def __init__(self, model_name: str = "gpt-4o-mini", client: AsyncOpenAI | None = None):
        self.client = client or AsyncOpenAI(max_retries=5)
        self.model_name = model_name

    @retry(
        retry=retry_if_exception_type((ValidationError, EmptyModelOutput)),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[StructuredModelT],
        max_output_tokens: int = 450,
    ) -> StructuredModelT:
        completion = await self.client.chat.completions.parse(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Return only the requested output."},
                {"role": "user", "content": prompt},
            ],
            response_format=response_model,
            temperature=0.0,
            max_tokens=max_output_tokens,
        )
        message = completion.choices[0].message
        if message.refusal:
            raise ModelRefusal(message.refusal)
        if message.parsed is None:
            raise EmptyModelOutput("the reply holds no parsed payload")
        return message.parsed
