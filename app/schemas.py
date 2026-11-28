"""Validated HTTP request/response schemas."""

from pydantic import BaseModel, ConfigDict, Field


class TranslationRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(
        min_length=1,
        max_length=2000,
        description="English text to translate into Modern Standard Arabic.",
        examples=["The mail doesn't stop!"],
    )


class TranslationResponse(BaseModel):
    source_text: str
    translated_text: str
    source_tokens: int = Field(ge=1)
    model: str
    device: str
    latency_ms: float = Field(ge=0)
