from pydantic import BaseModel, Field
from typing import Optional


class ComponentLatencies(BaseModel):
    connection_latency_ms: Optional[float] = None
    turn_latencies: list = Field(default_factory=list)
    other_latencies: list = Field(default_factory=list)


class TranscriberLatencies(ComponentLatencies):
    # Caller speech the ASR heard start but returned no words for: {"start_ms", "end_ms", "provider"}.
    speech_without_transcript: list = Field(default_factory=list)
