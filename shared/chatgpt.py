from typing import Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

StructuredModelT = TypeVar("StructuredModelT", bound=BaseModel)


class ChatGPTWrapper:
    """One structured-output call. The SDK reads OPENAI_API_KEY and retries network errors itself."""

    def __init__(self, model_name: str, client: OpenAI | None = None):
        self.model_name = model_name
        self.client = client or OpenAI(max_retries=5)

    def ask_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[StructuredModelT],
        temperature: float = 0.0,
    ) -> StructuredModelT:
        completion = self.client.chat.completions.parse(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_model,
            temperature=temperature,
        )
        message = completion.choices[0].message
        if message.refusal:
            raise RuntimeError(f"Model refusal: {message.refusal}")
        if message.parsed is None:
            raise RuntimeError("The reply holds no parsed payload")
        return message.parsed
