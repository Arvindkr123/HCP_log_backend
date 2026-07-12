from typing import Any

from pydantic import BaseModel, Field


class InteractionLogCreate(BaseModel):
    hcpName: str = ""
    interactionType: str = ""
    date: str = ""
    time: str = ""
    attendees: str = ""
    topics: str = ""
    materials: str = ""
    outcomes: str = ""
    sentiment: str = ""
    samples: list[str] = Field(default_factory=list)
    followUps: list[dict[str, Any]] = Field(default_factory=list)
    chatInput: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
