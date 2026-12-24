"""Graph routing on a decision model: a hop's edges are one choice question, weighed together instead of decoded."""

import asyncio
import json
import time
from typing import Optional

from bolna.helpers.logger_config import configure_logger
from bolna.llms.decision_model import Decision, DecisionError, DecisionModel
from bolna.llms.routing_stream import CONFIDENCE_KEY, STAY_TOOL, TRAILING_KEYS

logger = configure_logger(__name__)

# Decision API failures in a row after which the rest of the call routes on the LLM router.
FAILURES_BEFORE_SWITCHING_OFF = 3

INSTRUCTIONS = (
    "Select the one edge that matches the caller's latest completed response. "
    "If no edge matches, stay on the current node."
)
_SPEAKER = {"assistant": "Agent", "user": "Caller", "tool": "Tool result"}


def routing_context(messages: list) -> str:
    """The routing prompt as one context: its system prompt, then the turns the router was given."""
    system = "\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
    turns = "\n".join(
        f"{_SPEAKER.get(m['role'], m['role'])}: {(m.get('content') or '').strip()}"
        for m in messages
        if m["role"] != "system"
    )
    return f"{system}\n\n# Conversation so far\n{turns}"


def edge_choices(tools: list) -> dict:
    """Each edge's routing tool, by name, with its description as what choosing it means."""
    return {t["function"]["name"]: t["function"].get("description") or t["function"]["name"] for t in tools}


def _has_own_parameters(edge: dict) -> bool:
    properties = (edge["function"].get("parameters") or {}).get("properties") or {}
    return any(k not in TRAILING_KEYS for k in properties)


class DecisionRouter:
    """Routes on a decision model; the LLM router fills edge parameters and routes the hops it cannot."""

    def __init__(self, decision_model: DecisionModel, llm_router, llm_router_identity: tuple):
        self.decision_model = decision_model
        self.llm_router = llm_router
        # (provider, model, reasoning effort), as the graph agent reports a routing call.
        self.llm_router_identity = llm_router_identity
        self._decides = decision_model.available
        self._failures = 0

    async def route(self, messages, tools, tool_choice="required", meta_info=None):
        tools = json.loads(tools) if isinstance(tools, str) else tools
        decision = await self._decide(messages, tools) if self._decides else None
        if decision is None:
            self._log_llm_router_request("Routing this hop", meta_info)
            routed = await self.llm_router.route(messages, tools, tool_choice, meta_info)
            # Marked so the hop is reported under the router that answered it.
            return routed and {**routed, "routed_by": self.llm_router_identity}
        parameters, tail = await self._edge_parameters(messages, tools, decision, meta_info)
        if parameters is None:
            # A move without the edge's parameters would leave the next node short of values it needs.
            choice, arguments = STAY_TOOL, {}
        else:
            choice, arguments = decision.choice, {**parameters, CONFIDENCE_KEY: decision.confidence}
        return {
            "function_name": choice,
            "arguments": arguments,
            "usage": decision.usage,
            "service_tier": None,
            "overflowed": False,
            "routing_tail": tail,
        }

    async def _decide(self, messages, tools) -> Optional[Decision]:
        provider = self.decision_model.provider.value
        try:
            decision = await self.decision_model.choose(routing_context(messages), INSTRUCTIONS, edge_choices(tools))
        except DecisionError as e:
            # The API answered, so it is up: this hop alone routes on the LLM router.
            self._failures = 0
            logger.warning(f"No routing decision from {provider}, routing this hop on the LLM router: {e}")
            return None
        except Exception as e:
            # A timeout costs every later hop the same wait, so it switches decision routing off at once.
            timed_out = isinstance(e, asyncio.TimeoutError)
            self._failures = FAILURES_BEFORE_SWITCHING_OFF if timed_out else self._failures + 1
            self._decides = self._failures < FAILURES_BEFORE_SWITCHING_OFF
            scope = "this hop" if self._decides else "the rest of the call"
            logger.error(f"Decision routing on {provider} failed, routing {scope} on the LLM router: {e!r}")
            return None
        self._failures = 0
        return decision

    async def _edge_parameters(self, messages, tools, decision: Decision, meta_info) -> tuple:
        """The chosen edge's parameters from the LLM router (None if it could not fill them), and that call's tail."""
        name = decision.choice
        if not _has_own_parameters(next(t for t in tools if t["function"]["name"] == name)):
            return {}, None
        # Forced on the whole routing request: offered the edge alone, the LLM copies the caller's words into it.
        forced = {"type": "function", "function": {"name": name}}
        self._log_llm_router_request(f"Filling the parameters of {name}", meta_info)
        started = time.perf_counter()
        try:
            filled = await self.llm_router.route(messages, tools, forced, meta_info)
        except Exception as e:
            filled = None
            request_id = (meta_info or {}).get("client_request_id")
            logger.error(f"Filling the parameters of {name} failed: {e!r} client_request_id={request_id}")
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        # A call that answered spent tokens, so its tail is reported whether or not it filled the edge.
        tail = asyncio.create_task(self._hop_tail(decision, filled, latency_ms)) if filled else None
        if not filled or filled.get("function_name") != name:
            logger.warning(f"Edge parameters for {name} could not be filled; staying on the node")
            return None, tail
        return {k: v for k, v in filled["arguments"].items() if k not in TRAILING_KEYS}, tail

    async def _hop_tail(self, decision: Decision, filled: dict, fill_latency_ms: float) -> dict:
        """The hop's usage, and under `parameter_fill` the LLM call that filled its parameters."""
        fill_tail = await filled["routing_tail"] if filled.get("routing_tail") else {}
        provider, model, _ = self.llm_router_identity
        fill = {
            "routing_provider": provider,
            "routing_model": model,
            "latency_ms": fill_latency_ms,
            "usage": fill_tail.get("usage") or filled.get("usage") or {},
        }
        return {"usage": decision.usage, "parameter_fill": fill}

    def _log_llm_router_request(self, call: str, meta_info) -> None:
        # The graph agent's routing lines name the decision model; only the LLM router receives the request id.
        provider, model, _ = self.llm_router_identity
        client_request_id = (meta_info or {}).get("client_request_id")
        logger.info(f"{call} on the LLM router provider={provider} model={model} client_request_id={client_request_id}")
