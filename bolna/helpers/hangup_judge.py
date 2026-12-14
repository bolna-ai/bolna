"""Jev's end_call question, asked on each caller turn: does the agent's next turn close the call?"""

import json
import time
from dataclasses import dataclass
from typing import Optional

from bolna.enums import DecisionProvider, LogComponent, LogDirection
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import convert_to_request_log
from bolna.llms.decision_model import DecisionModel

logger = configure_logger(__name__)

QUESTION_NAME = "end_call"
CONTINUE = "continue"
# The cut the benchmarks scored Jev at: a less confident end reason keeps the call going.
END_CONFIDENCE = 0.5
SPEAKERS = {"assistant": "agent", "user": "caller"}


def hangup_transcript(messages: list[dict]) -> list[dict]:
    """One numbered entry per spoken message, leaving out system rows, tool calls and injected control text."""
    transcript = []
    for message in messages:
        speaker = SPEAKERS.get(message.get("role"))
        text = message.get("content")
        if speaker is None or message.get("exclude_from_transcript") or not isinstance(text, str) or not text.strip():
            continue
        transcript.append({"turn": len(transcript) + 1, "speaker": speaker, "text": text})
    return transcript


@dataclass(frozen=True)
class HangupVerdict:
    # The criteria key to hang up on, or None to keep the call going.
    end_reason: Optional[str]
    latency_ms: float


class HangupJudge:
    """The end_call question the backend built for this call, and what asking it has cost so far."""

    def __init__(self, decision_model: DecisionModel, instructions: dict, criteria: dict):
        self.decision_model = decision_model
        self.instructions = instructions
        self.criteria = criteria
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @classmethod
    def from_config(cls, config: Optional[dict]) -> Optional["HangupJudge"]:
        """The judge for task_config["hangup_judge"], or None when the call hangs up the old way."""
        if not config:
            return None
        instructions, criteria = config.get("instructions"), config.get("criteria")
        if not instructions or not isinstance(criteria, dict) or CONTINUE not in criteria or len(criteria) < 2:
            logger.error("hangup_judge needs instructions, continue and an end reason; hanging up the old way")
            return None
        decision_model = DecisionModel(DecisionProvider.TYPESAFE.value, model=config.get("model"))
        if not decision_model.available:
            return None
        return cls(decision_model, instructions, criteria)

    @property
    def model(self) -> str:
        return f"{DecisionProvider.TYPESAFE.value}/{self.decision_model.model}"

    async def decide(self, transcript: list[dict], meta_info: dict, run_id: Optional[str]) -> HangupVerdict:
        """Jev's verdict after the caller's last turn. Any failure keeps the call going, as the old check does."""
        state = {"transcript": transcript}
        log = {"meta_info": meta_info, "model": self.model, "component": LogComponent.HANGUP_JUDGE, "run_id": run_id}
        convert_to_request_log(message=json.dumps(state), direction=LogDirection.REQUEST, **log)
        started = time.perf_counter()
        try:
            decision = await self.decision_model.choose(
                state, self.instructions, self.criteria, question_name=QUESTION_NAME
            )
        except Exception as e:
            logger.warning(f"Hangup judge failed, the call goes on | error={type(e).__name__}: {e}")
            return HangupVerdict(None, round((time.perf_counter() - started) * 1000, 2))
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        input_tokens = decision.usage.get("input_tokens") or 0
        output_tokens = decision.usage.get("output_tokens") or 0
        self.requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        ends = decision.choice != CONTINUE and (decision.confidence or 0) >= END_CONFIDENCE
        convert_to_request_log(
            message=json.dumps({"choice": decision.choice, "confidence": decision.confidence, "end_call": ends}),
            direction=LogDirection.RESPONSE,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency=latency_ms / 1000,
            **log,
        )
        return HangupVerdict(decision.choice if ends else None, latency_ms)

    def usage(self) -> Optional[dict]:
        """The call's Jev spend for the task output, or None when Jev never answered."""
        if not self.requests:
            return None
        return {
            "model": self.model,
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
