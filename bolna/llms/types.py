from typing import Annotated, Any, List, Optional, Union

from pydantic import BaseModel, BeforeValidator, ConfigDict

from bolna.enums import ToolScope
from bolna.helpers.utils import token_count

TokenCount = Annotated[Optional[int], BeforeValidator(token_count)]


class APIParams(BaseModel):
    url: Optional[str] = None
    method: Optional[str] = "POST"
    api_token: Optional[str] = None
    param: Optional[Union[str, dict]] = None
    headers: Optional[Union[str, dict]] = None
    pre_call_message: Optional[Union[str, dict]] = None
    pre_call_webhook_url: Optional[str] = None
    pre_call_webhook_param: Optional[Union[str, dict]] = None
    # Graph-agent tool scope; None == GLOBAL. NODE limits visibility to ``nodes``.
    scope: Optional[ToolScope] = None
    nodes: Optional[List[str]] = None


class LatencyData(BaseModel):
    sequence_id: Optional[int] = None
    first_token_latency_ms: Optional[float] = None
    total_stream_duration_ms: Optional[float] = None
    connection_latency_ms: Optional[float] = None
    service_tier: Optional[str] = None
    llm_host: Optional[str] = None
    reasoning_effort: Optional[str] = None
    verbosity: Optional[str] = None


class FunctionCallPayload(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    url: Optional[str] = None
    method: Optional[str] = None
    param: Any = None
    api_token: Optional[str] = None
    headers: Optional[dict] = None
    model_args: dict = {}
    meta_info: dict = {}
    called_fun: str = ""
    model_response: list[dict] = []
    tool_call_id: str = ""
    textual_response: Optional[str] = None
    resp: Any = None
    # What the model passed the tool. Kept apart from the fields above, which are the tool's own
    # settings and the call's bookkeeping, so an argument of the same name never replaces one.
    arguments: dict = {}


class LLMStreamChunk(BaseModel):
    """Single chunk yielded from LLM generate_stream methods."""

    # A tool-call chunk gets its token counts after it is built.
    model_config = ConfigDict(validate_assignment=True)

    data: Any = None
    end_of_stream: bool = False
    latency: Optional[LatencyData] = None
    is_function_call: bool = False
    function_name: Optional[str] = None
    function_message: Optional[Union[str, dict]] = None
    input_tokens: TokenCount = None
    output_tokens: TokenCount = None
    reasoning_tokens: TokenCount = None
    cached_tokens: TokenCount = None
    overflowed: bool = False
    reasoning_content: Optional[str] = None
