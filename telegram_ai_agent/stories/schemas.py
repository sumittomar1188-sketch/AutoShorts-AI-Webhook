"""Validated emotion-analysis output for generated stories."""

from pydantic import BaseModel, ConfigDict, Field


class EmotionMoment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str = Field(min_length=1, max_length=32)
    emotion: str = Field(min_length=1, max_length=64)
    intensity: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=500)


class EmotionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dominant_emotion: str = Field(min_length=1, max_length=64)
    secondary_emotions: list[str] = Field(max_length=5)
    emotion_timeline: list[EmotionMoment] = Field(min_length=2, max_length=5)
    overall_tone: str = Field(min_length=1, max_length=128)
    audience_impact: str = Field(min_length=1, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)
