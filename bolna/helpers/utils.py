from datetime import datetime
from functools import lru_cache
from typing import Union, Optional
from urllib.parse import quote, urlsplit
import json
import asyncio
import time
import math
import re
import copy
import difflib
import hashlib
import os
import traceback
import io
import wave
import numpy as np
import aiofiles
import scipy.signal
from scipy.io import wavfile
from botocore.exceptions import BotoCoreError, ClientError
from aiobotocore.config import AioConfig
from aiobotocore.session import AioSession
from contextlib import contextmanager
from enum import Enum
from dotenv import load_dotenv
from pydantic import create_model
from .logger_config import configure_logger
from bolna.constants import (
    CARTESIA_PRONUNCIATION_DICT_MODEL_PREFIXES,
    CONTENT_POLICY_ERROR_MARKERS,
    HAN_CHARACTER_RANGES,
    PREPROCESS_DIR,
    PRE_FUNCTION_CALL_MESSAGE,
    SONIOX_REGION_HOSTS,
    SONIOX_WEBSOCKET_HOST,
    TRANSFERING_CALL_FILLER,
    END_CALL_FUNCTION_PREFIX,
    TRANSFER_CALL_FUNCTION_PREFIX,
    UPDATE_MEMORY_FUNCTION_NAME,
)
from bolna.enums import LogComponent, LogDirection, NodeType, SynthesizerProvider, UsageSource
from bolna.helpers.limits import OVERSIZED_FORMAT_NUMBER
from bolna.prompts import DATE_PROMPT
from pydub import AudioSegment
import audioop

logger = configure_logger(__name__)
load_dotenv()
BUCKET_NAME = os.getenv("BUCKET_NAME")
RECORDING_BUCKET_NAME = os.getenv("RECORDING_BUCKET_NAME")
RECORDING_BUCKET_URL = os.getenv("RECORDING_BUCKET_URL")
# Requests one process may have open to S3 at once, shared by every call it serves.
S3_MAX_CONNECTIONS = 50
# Each event loop's S3 client, as a future so concurrent first uses share one.
_s3_clients = {}

_LOG_DIR = "./logs"
os.makedirs(_LOG_DIR, exist_ok=True)
_log_header_written = set()
# run_id -> the list collect_usage_rows is filling for it.
_usage_rows = {}


HAN_CHARACTERS = "".join(f"{chr(low)}-{chr(high)}" for low, high in HAN_CHARACTER_RANGES)
HAN_CHARACTER = re.compile(f"[{HAN_CHARACTERS}]")
WORD_TOKEN = re.compile(f"[{HAN_CHARACTERS}]|[^\\W{HAN_CHARACTERS}]+")


def word_tokens(text: str) -> list[str]:
    """Word tokens (regex \\w runs), with each Chinese character its own token."""
    return WORD_TOKEN.findall(text or "")


def spoken_word_count(text: str) -> int:
    """Words in a transcript, counting each Chinese character as a word: Chinese has no spaces, so a
    whole sentence would otherwise read as one word. Text without Chinese counts as it always has."""
    if not HAN_CHARACTER.search(text or ""):
        return len(text.split(" "))
    return len(word_tokens(text))


class DictWithMissing(dict):
    def __missing__(self, key):
        return ""


# Server-owned telephony ids; never exposed to the model (prompt var, {placeholder}, or tool param).
SERVER_OWNED_CALL_IDENTIFIERS = frozenset({"call_sid", "stream_sid"})

# Public so dashboard/frontend mirror it; hyphens in dot segments only, keeping {price-list} a non-match.
VARIABLE_PATH = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+|\[[^\[\]{}]+\])*"

# {{path}} before {path}; non-paths match nothing so JSON survives, and there is no {{ -> { unescaping.
PROMPT_TOKEN_PATTERN = re.compile(
    r"\{\{\s*(?P<double>" + VARIABLE_PATH + r")\s*\}\}|\{(?P<single>" + VARIABLE_PATH + r")(?P<spec>:[^{}]*)?\}"
)

# A rendered prompt past this is more than any model reads. Values stop filling in once it is reached.
MAX_RENDERED_PROMPT_CHARS = 4_000_000


def parse_json_container(value):
    """A JSON object/array that arrived as a string -> the parsed container, else unchanged.

    Callers hand us variables in whatever shape their transport produced: the web-call panel
    parses JSON client-side, but a telephony /call payload (or any API caller) commonly sends
    the same value as a JSON *string*. Only objects and arrays are accepted — a bare number or
    quoted string stays a string, so "720" never silently becomes an int.
    """
    if not isinstance(value, str):
        return value
    trimmed = value.strip()
    if not trimmed.startswith("{") and not trimmed.startswith("["):
        return value
    try:
        parsed = json.loads(trimmed)
    except (ValueError, TypeError):
        return value
    return parsed if isinstance(parsed, (dict, list)) else value


def resolve_variable_path(path, data):
    """Walk a dotted/indexed path through nested dicts and lists.

    Returns (found, value). `a.b.c`, `a.0.b` and the legacy `a[b][c]` all resolve.

    A stringified JSON payload is parsed ONLY when a path actually walks into it. Doing it
    here rather than at ingress is what keeps existing prompts byte-identical: a bare {var}
    or {{var}} never triggers parsing, so a string-valued variable still renders as the exact
    string it always did.
    """
    current = data
    for part in path.replace("[", ".").replace("]", "").split("."):
        if not part:
            continue
        current = parse_json_container(current)
        if isinstance(current, dict):
            if part not in current:
                return False, None
            current = current[part]
        elif isinstance(current, (list, tuple)):
            if not part.lstrip("-").isdigit():
                return False, None
            index = int(part)
            if not -len(current) <= index < len(current):
                return False, None
            current = current[index]
        else:
            return False, None
    return True, current


def render_variable_value(value, as_json=False):
    """Stringify a resolved value.

    as_json is set only for the {{path}} syntax, where dicts and lists become real JSON
    (a Python repr emits single quotes and True/None, which the model cannot parse).
    The legacy {path} syntax keeps str(), because prod recipient_data already carries
    object-valued variables — product_details, items, cart_data_json, nearest_store —
    and switching those to JSON would change output on live calls.
    """
    if isinstance(value, str):
        return value
    if as_json and isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def render_prompt(template, data, missing=""):
    """Substitute {{path}} and {path} variables into a prompt.

    Replaces str.format_map, which parsed every brace and therefore raised on any
    JSON literal in the prompt — and because callers swallowed that exception, one
    JSON snippet silently left EVERY variable in the prompt unsubstituted.

    An unresolved {{path}} unescapes to {path}, preserving the legacy meaning of a
    double-braced identifier. An unresolved {path} renders `missing`, matching the
    previous DictWithMissing.

    missing=None is partial-fill mode: substitute only what resolves and leave every
    other token byte-identical. Agent template seeding needs this, because its leftover
    placeholders are the runtime variables and must survive to the live call.

    The result never passes MAX_RENDERED_PROMPT_CHARS (or the template's own length when that
    is longer): a token whose value would cross it stays as written.
    """
    if not template or not isinstance(template, str):
        return template
    if not isinstance(data, dict):
        data = {}

    def rendered(match):
        """The text a token becomes, or None when it stays as written."""
        double = match.group("double")
        path = double if double is not None else match.group("single")
        spec = match.group("spec")
        found, value = resolve_variable_path(path, data)
        if not found:
            # Unresolved spec tokens stay literal — more likely pseudo-JSON like "{name: string}" than a variable.
            if missing is None or spec:
                return None
            return "{" + path + "}" if double is not None else missing
        if spec:
            # Partial fill leaves specs alone; applying one here would bake a seed-time value into the template.
            if missing is None or OVERSIZED_FORMAT_NUMBER.search(spec):
                return None
            try:
                return format(value, spec[1:])
            except Exception:
                # Broad on purpose: an escaping error upstream would lose every variable, as format_map did.
                return None
        return render_variable_value(value, as_json=double is not None)

    room = max(MAX_RENDERED_PROMPT_CHARS - len(template), 0)
    # One render per distinct variable, however often the prompt names it. A text too long to fit keeps its length only.
    texts, oversize = {}, {}

    def substitute(match):
        nonlocal room
        token = match.group(0)
        variable = (match.group("double"), match.group("single"), match.group("spec"))
        if oversize.get(variable, 0) - len(token) > room:
            return token
        text = texts[variable] if variable in texts else rendered(match)
        if text is None:
            texts[variable] = None
            return token
        growth = len(text) - len(token)
        if growth > room:
            oversize[variable] = len(text)
            return token
        texts[variable] = text
        room -= growth
        return text

    try:
        return PROMPT_TOKEN_PATTERN.sub(substitute, template)
    except Exception as e:
        logger.error(f"render_prompt failed, returning template unchanged: {e}")
        return template


def load_file(file_path, is_json=False):
    data = None
    with open(file_path, "r") as f:
        if is_json:
            data = json.load(f)
        else:
            data = f.read()

    return data


def write_json_file(file_path, data):
    with open(file_path, "w") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def resolve_deepgram_mip_opt_out(value=None):
    """Per-agent value wins; unset falls back to the fleet-wide DEEPGRAM_MIP_OPT_OUT env."""
    if value is not None:
        return bool(value)
    return os.getenv("DEEPGRAM_MIP_OPT_OUT", "false").lower() == "true"


def safe_log_text(text, limit=120):
    """Strip control chars from caller text and truncate — blocks forged log entries."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))[:limit]


def url_part(value) -> str:
    """A value as one URL path segment or one query value: it adds no segment, parameter or fragment."""
    # A colon separates nothing in either place, and model names carry one.
    return quote(str(value), safe=":")


def create_ws_data_packet(data, meta_info=None, is_md5_hash=False, llm_generated=False):
    metadata = copy.deepcopy(meta_info)
    if meta_info is not None:  # It'll be none in case we connect through dashboard playground
        metadata["is_md5_hash"] = is_md5_hash
        metadata["llm_generated"] = llm_generated
    return {"data": data, "meta_info": metadata}


def int2float(sound):
    abs_max = np.abs(sound).max()
    sound = sound.astype("float32")
    if abs_max > 0:
        sound *= 1 / 32768
    sound = sound.squeeze()  # depends on the use case
    return sound


def float2int(sound):
    sound = np.int16(sound * 32767)
    return sound


def mu_law_encode(audio, quantization_channels=256):
    mu = quantization_channels - 1
    safe_audio_abs = np.minimum(np.abs(audio), 1.0)
    magnitude = np.log1p(mu * safe_audio_abs) / np.log1p(mu)
    signal = np.sign(audio) * magnitude
    return ((signal + 1) / 2 * mu + 0.5).astype(np.int32)


def float32_to_int16(float_audio):
    float_audio = np.clip(float_audio, -1.0, 1.0)
    int16_audio = (float_audio * 32767).astype(np.int16)
    return int16_audio


def wav_bytes_to_pcm(wav_bytes):
    wav_buffer = io.BytesIO(wav_bytes)
    rate, data = wavfile.read(wav_buffer)
    if data.dtype == np.int16:
        return data.tobytes()
    if data.dtype == np.float32:
        data = float32_to_int16(data)
        return data.tobytes()


# def wav_bytes_to_pcm(wav_bytes):
#     wav_buffer = io.BytesIO(wav_bytes)
#     with wave.open(wav_buffer, 'rb') as wav_file:
#         pcm_data = wav_file.readframes(wav_file.getnframes())
#     return pcm_data

# def wav_bytes_to_pcm(wav_bytes):
#     wav_buffer = io.BytesIO(wav_bytes)
#     audio = AudioSegment.from_file(wav_buffer, format="wav")
#     pcm_data = audio.raw_data
#     return pcm_data


def raw_to_mulaw(raw_bytes):
    # Convert bytes to numpy array of int16 values
    samples = np.frombuffer(raw_bytes, dtype=np.int16)
    samples = samples.astype(np.float32) / (2**15)
    mulaw_encoded = mu_law_encode(samples)
    return mulaw_encoded


async def s3_client():
    """This event loop's S3 client, made once and kept: making one blocks the loop for tens of milliseconds."""
    loop = asyncio.get_running_loop()
    for closed in [other for other in _s3_clients if other.is_closed()]:
        del _s3_clients[closed]
    client = _s3_clients.get(loop)
    if client is None or client.cancelled():
        client = _s3_clients[loop] = asyncio.ensure_future(_open_s3_client())
    try:
        return await asyncio.shield(client)
    except Exception:
        if _s3_clients.get(loop) is client:
            del _s3_clients[loop]
        raise


async def _open_s3_client():
    config = AioConfig(max_pool_connections=S3_MAX_CONNECTIONS)
    return await AioSession().create_client("s3", config=config).__aenter__()


async def get_s3_file(bucket_name=BUCKET_NAME, file_key=""):
    s3 = await s3_client()
    try:
        response = await s3.get_object(Bucket=bucket_name, Key=file_key)
        async with response["Body"] as body:
            return await body.read()
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "NoSuchKey":
            logger.info("No S3 object at the requested key")
        else:
            logger.error(error)
    except BotoCoreError as error:
        logger.error(error)


async def delete_s3_file_by_prefix(bucket_name, file_key):
    s3 = await s3_client()
    try:
        paginator = s3.get_paginator("list_objects")
        async for result in paginator.paginate(Bucket=bucket_name, Prefix=file_key):
            tasks = []
            for file in result.get("Contents", []):
                tasks.append(s3.delete_object(Bucket=bucket_name, Key=file["Key"]))
            await asyncio.gather(*tasks)
        return True
    except (BotoCoreError, ClientError) as error:
        logger.error(error)
        return error


async def list_s3_objects(bucket_name, prefix):
    """(key, last-modified epoch seconds, ETag) for every object under prefix."""
    s3 = await s3_client()
    objects = []
    paginator = s3.get_paginator("list_objects_v2")
    async for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
        for item in page.get("Contents", []):
            objects.append((item["Key"], item["LastModified"].timestamp(), item["ETag"]))
    return objects


async def put_s3_file_if(bucket_name, file_key, file_data, **condition):
    """Write file_data only under condition (IfNoneMatch="*" or IfMatch=<ETag>): the written object's ETag, False when
    the condition failed, None while a conflicting conditional write of the key is still in progress."""
    s3 = await s3_client()
    try:
        response = await s3.put_object(Bucket=bucket_name, Key=file_key, Body=file_data, **condition)
        return response["ETag"]
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code == "PreconditionFailed":
            return False
        if code == "ConditionalRequestConflict":
            return None
        raise


async def s3_file_version(bucket_name, file_key):
    """(last-modified epoch seconds, ETag) of a stored object."""
    s3 = await s3_client()
    stored = await s3.head_object(Bucket=bucket_name, Key=file_key)
    return stored["LastModified"].timestamp(), stored["ETag"]


async def store_file(
    bucket_name=None, file_key=None, file_data=None, content_type="json", local=False, preprocess_dir=None
):
    """Write file_data to S3, or under PREPROCESS_DIR when local; True once it is written."""
    if not local:
        s3 = await s3_client()
        data = json.dumps(file_data) if content_type == "json" else file_data
        try:
            await s3.put_object(Bucket=bucket_name, Key=file_key, Body=data)
            return True
        except (BotoCoreError, ClientError) as error:
            logger.error(error)
        except Exception as e:
            logger.error("Exception occurred while s3 put object: {}".format(e))
        return False
    if local:
        dir_name = PREPROCESS_DIR if preprocess_dir is None else preprocess_dir
        directory_path = os.path.join(dir_name, os.path.dirname(file_key))
        os.makedirs(directory_path, exist_ok=True)
        try:
            logger.info(f"Writing to {dir_name}/{file_key} ")
            if content_type == "json":
                with open(f"{dir_name}/{file_key}", "w") as f:
                    data = json.dumps(file_data)
                    f.write(data)
            elif content_type in ["csv"]:
                with open(f"{dir_name}/{file_key}", "w") as f:
                    data = file_data
                    f.write(data)
            else:
                with open(f"{dir_name}/{file_key}", "wb") as f:
                    data = file_data
                    f.write(data)
            return True
        except Exception as e:
            logger.error(f"Could not save local file {e}")
            return False


def agent_audio_key(filename, audio_format, agent_name=None, assistant_id=None, local=False):
    """Where an agent's stored clip lives: a path under PREPROCESS_DIR locally, an S3 key otherwise."""
    if local:
        return f"{agent_name}/{audio_format}/{filename}.{audio_format}"
    return f"{assistant_id}/audio/{filename}.{audio_format}"


async def get_raw_audio_bytes(
    filename, agent_name=None, audio_format="mp3", assistant_id=None, local=False, is_location=False
):
    # we are already storing pcm formatted audio in the filler config. No need to encode/decode them further
    audio_data = None
    if local:
        if not is_location:
            file_name = f"{PREPROCESS_DIR}/{agent_audio_key(filename, audio_format, agent_name=agent_name, local=True)}"
        else:
            file_name = filename
        if os.path.isfile(file_name):
            with open(file_name, "rb") as file:
                # Read the entire file content into a variable
                audio_data = file.read()
        else:
            audio_data = None
    else:
        if not is_location:
            object_key = agent_audio_key(filename, audio_format, assistant_id=assistant_id)
        else:
            object_key = filename

        logger.info(f"Reading {object_key}")
        audio_data = await get_s3_file(BUCKET_NAME, object_key)

    return audio_data


async def store_raw_audio_bytes(audio, filename, agent_name=None, audio_format="mp3", assistant_id=None, local=False):
    """Store a clip where get_raw_audio_bytes reads it back unless one is already there: True when this one is stored,
    False when another is, None while another write of it is still landing."""
    file_key = agent_audio_key(filename, audio_format, agent_name=agent_name, assistant_id=assistant_id, local=local)
    if not local:
        etag = await put_s3_file_if(BUCKET_NAME, file_key, audio, IfNoneMatch="*")
        return None if etag is None else bool(etag)
    path = os.path.realpath(os.path.join(PREPROCESS_DIR, file_key))
    if not path.startswith(os.path.realpath(PREPROCESS_DIR) + os.sep):
        raise ValueError(f"Clip path {file_key} is outside {PREPROCESS_DIR}")
    if os.path.isfile(path):
        return False
    return await store_file(file_key=file_key, file_data=audio, content_type=audio_format, local=True)


def scalar_fields(data, max_len=120):
    """Field map with containers elided and long strings truncated, for logging a config by shape."""
    summary = {}
    for key, value in (data or {}).items():
        if isinstance(value, (dict, list, tuple, set, bytes)):
            summary[key] = f"<{type(value).__name__}[{len(value)}]>"
        elif isinstance(value, str) and len(value) > max_len:
            summary[key] = f"{value[:max_len]}...<{len(value)}>"
        else:
            summary[key] = value
    return summary


def get_md5_hash(text):
    # Non-security hash (cache keys / ids); usedforsecurity=False documents that and clears bandit B324.
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()


def static_node_audio_key(
    text, provider=None, voice=None, voice_id=None, model=None, render_settings="", pronunciation=None
):
    """S3 filename stem for a static-node clip, bound to the voice and slider settings it was rendered with."""
    identity = "|".join(str(part or "") for part in (provider, voice, voice_id, model))
    if render_settings:
        identity = f"{identity}|{render_settings}"
    # Only joins the key when set, so clips rendered without a dictionary keep their keys.
    if pronunciation:
        identity = f"{identity}|{pronunciation}"
    return get_md5_hash(f"{identity}|{text}")


EXPRESSIVE_TAGS_AUDIO_VERSION = 1  # bump when the tag conversion changes, so audio stored before it is not replayed


def tts_voice_identity(provider, provider_config, pronunciation_rules=None, expressive_tags=False):
    """Digest of every synthesizer setting that shapes the rendered audio."""
    rules = [rule.model_dump() if hasattr(rule, "model_dump") else rule for rule in pronunciation_rules or []]
    settings = {"provider": provider, "provider_config": provider_config, "pronunciation_rules": rules}
    if expressive_tags:
        settings["expressive_tags"] = EXPRESSIVE_TAGS_AUDIO_VERSION
    return get_md5_hash(json.dumps(settings, sort_keys=True, default=str))


def fixed_line_clip_key(text, voice_identity, wire_format):
    """Filename stem for a stored fixed-line clip, bound to its voice and wire format; a new month renders it afresh."""
    month = time.strftime("%Y-%m", time.gmtime())
    return get_md5_hash(f"{voice_identity}|{wire_format}|{month}|{text}")


def has_template_variables(message_config):
    """True when any language's text carries a {variable}, so it renders differently per call."""
    texts = message_config.values() if isinstance(message_config, dict) else [message_config]
    return any(isinstance(text, str) and render_prompt(text, {}) != text for text in texts)


def cartesia_supports_pronunciation_dict(model):
    return (model or "").startswith(CARTESIA_PRONUNCIATION_DICT_MODEL_PREFIXES)


def pronunciation_rules_digest(rules):
    """Stable digest of a synthesizer's pronunciation rules; empty when there are none."""
    pairs = []
    for rule in rules or []:
        rule = rule.model_dump() if hasattr(rule, "model_dump") else rule
        pairs.append([rule.get("word"), rule.get("say_as")])
    if not pairs:
        return ""
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest()[:16]


def pronunciation_dictionary_key(provider, provider_config, pronunciation_rules=None, on_platform_key=False):
    """The provider pronunciation dictionaries a synthesizer config applies, as a cache-key part.

    Empty when none apply, including a dictionary set on a model that ignores it. On Bolna's key the
    dictionary is Bolna's own copy, keyed by its rules so one clip serves every region's copy."""
    if hasattr(provider_config, "model_dump"):
        provider_config = provider_config.model_dump()
    config = provider_config or {}
    key = ""
    if provider == SynthesizerProvider.ELEVENLABS.value:
        locators = [
            locator.model_dump() if hasattr(locator, "model_dump") else locator
            for locator in config.get("pronunciation_dictionary_locators") or []
        ]
        key = ",".join(
            f"{locator.get('pronunciation_dictionary_id')}:{locator.get('version_id')}" for locator in locators
        )
    elif provider == SynthesizerProvider.CARTESIA.value and cartesia_supports_pronunciation_dict(config.get("model")):
        key = config.get("pronunciation_dict_id") or ""
        if key and config.get("pronunciation_dict_fingerprint"):
            key = f"{key}@{config['pronunciation_dict_fingerprint']}"
    # A dictionary edited in place keeps its ID, so the rules join the key to stop old clips matching.
    digest = pronunciation_rules_digest(pronunciation_rules) if key else ""
    if on_platform_key and digest:
        return digest
    return f"{key}#{digest}" if digest else key


def static_node_ends_call(node: Optional[dict]) -> bool:
    """A static node set to end_call hangs up after its message when it has no transitions to route on."""
    return bool(node) and node.get("function_call") == END_CALL_FUNCTION_PREFIX and not node.get("edges")


def is_valid_md5(hash_string):
    return bool(re.fullmatch(r"[0-9a-f]{32}", hash_string))


def split_payload(payload, max_size=500 * 1024):
    if len(payload) <= max_size:
        return payload
    return [payload[i : i + max_size] for i in range(0, len(payload), max_size)]


def get_required_input_types(task):
    input_types = dict()
    for i, chain in enumerate(task["toolchain"]["pipelines"]):
        first_model = chain[0]
        # An s2s pipeline takes caller audio directly, with no transcriber in front of it.
        if chain[0] in ("transcriber", "s2s"):
            input_types["audio"] = i
        elif chain[0] == "synthesizer" or chain[0] == "llm":
            input_types["text"] = i
    return input_types


def is_s2s_agent(task):
    """True when a task runs speech-to-speech instead of the transcriber/LLM/synthesizer chain."""
    if not isinstance(task, dict):
        return False
    return bool((task.get("tools_config") or {}).get("s2s"))


def format_messages(messages, use_system_prompt=False, include_tools=False):
    formatted_string = ""
    for message in messages:
        # Control tokens the engine injects for the LLM; the caller never said them.
        if message.get("exclude_from_transcript"):
            continue
        role = message["role"]
        content = message.get("content")
        tool_calls = message.get("tool_calls")

        if use_system_prompt and role == "system":
            if content:
                try:
                    formatted_string += "system: " + content + "\n"
                except Exception as e:
                    pass
        elif role == "assistant":
            if content:
                formatted_string += "assistant: " + content + "\n"
            if include_tools and tool_calls:
                for tc in tool_calls:
                    try:
                        formatted_string += "assistant_tool_call: " + str(tc) + "\n"
                    except Exception as e:
                        logger.warning(f"Error formatting tool call content: {e}")
        elif role == "user":
            if content:
                formatted_string += "user: " + content + "\n"
        elif include_tools and role == "tool":
            if content:
                tool_call_id = message.get("tool_call_id", "")
                formatted_string += f"tool_response: ({tool_call_id}): " + content + "\n"

    return formatted_string


def enrich_context_with_time_variables(context_data, timezone):
    """Inject time variables into context_data['recipient_data']
    so users can reference {current_date}, {current_time}, etc. in prompts
    and use current_hour, current_weekday, etc. in expression routing."""
    if context_data is None:
        return
    if isinstance(timezone, str):
        import pytz

        timezone = pytz.timezone(timezone)
    now = datetime.now(timezone)
    recipient_data = context_data.setdefault("recipient_data", {})
    if isinstance(recipient_data, dict):
        recipient_data["current_date"] = now.strftime("%A, %B %d, %Y")
        recipient_data["current_time"] = now.strftime("%I:%M:%S %p")
        recipient_data["timezone"] = str(timezone)
        recipient_data["current_hour"] = now.hour
        recipient_data["current_minute"] = now.minute
        recipient_data["current_weekday"] = now.strftime("%A").lower()
        recipient_data["current_day"] = now.day
        recipient_data["current_month"] = now.month
        recipient_data["current_year"] = now.year


def update_prompt_with_context(prompt, context_data, lang_code=None):
    if not context_data or not isinstance(context_data.get("recipient_data"), dict):
        return render_prompt(prompt, {})
    # A {call_sid}/{stream_sid} template renders empty instead of leaking the real id.
    recipient_data = {k: v for k, v in context_data["recipient_data"].items() if k not in SERVER_OWNED_CALL_IDENTIFIERS}
    if lang_code and recipient_data.get(lang_code) and isinstance(recipient_data[lang_code], dict):
        recipient_data.update(recipient_data[lang_code])
    return render_prompt(prompt, recipient_data)


async def get_prompt_responses(assistant_id, local=False):
    filepath = f"{PREPROCESS_DIR}/{assistant_id}/conversation_details.json"
    data = ""
    if local:
        logger.info("Loading up the conversation details from the local file")
        try:
            with open(filepath, "r") as json_file:
                data = json.load(json_file)
        except Exception as e:
            logger.error(f"Could not load up the dataset {e}")
    else:
        key = f"{assistant_id}/conversation_details.json"
        logger.info(f"Loading up the conversation details from the s3 file BUCKET_NAME {BUCKET_NAME} {key}")
        try:
            response = await get_s3_file(BUCKET_NAME, key)
            file_content = response.decode("utf-8")
            json_content = json.loads(file_content)
            return json_content

        except Exception as e:
            traceback.print_exc()
            print(f"An error occurred: {e}")
            return None

    return data


async def execute_tasks_in_chunks(tasks, chunk_size=10):
    task_chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]

    for chunk in task_chunks:
        await asyncio.gather(*chunk)


def has_placeholders(s):
    return bool(re.search(r"\{[^{}\s]*\}", s))


def infer_type(value):
    if isinstance(value, int):
        return (int, ...)
    elif isinstance(value, float):
        return (float, ...)
    elif isinstance(value, bool):
        return (bool, ...)
    elif isinstance(value, list):
        return (list, ...)
    elif isinstance(value, dict):
        return (dict, ...)
    else:
        return (str, ...)


def json_to_pydantic_schema(json_data):
    parsed_json = json.loads(json_data)

    fields = {key: infer_type(value) for key, value in parsed_json.items()}
    dynamic_model = create_model("DynamicModel", **fields)

    return dynamic_model.schema_json(indent=2)


def clean_json_string(json_str):
    if type(json_str) is not str:
        return json_str
    if json_str.startswith("```json") and json_str.endswith("```"):
        json_str = json_str[7:-3].strip()
    json_str = json_str.replace("###JSON Structure\n", "")
    return json_str


def yield_chunks_from_memory(audio_bytes, chunk_size=512):
    total_length = len(audio_bytes)
    for i in range(0, total_length, chunk_size):
        yield audio_bytes[i : i + chunk_size]


def pcm_to_wav_bytes(pcm_data, sample_rate=16000, num_channels=1, sample_width=2):
    if len(pcm_data) % 2 == 1:
        pcm_data += b"\x00"
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_data)
    return buffer.getvalue()


def convert_audio_to_wav(audio_bytes, source_format="flac"):
    logger.info(f"CONVERTING AUDIO TO WAV {source_format}")
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=source_format)
    logger.info(f"GOT audio wav {audio}")
    buffer = io.BytesIO()
    audio.export(buffer, format="wav")
    logger.info(f"SENDING BACK WAV")
    return buffer.getvalue()


def wav_bytes_to_mp3(wav_bytes):
    audio = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")
    buffer = io.BytesIO()
    audio.export(buffer, format="mp3")
    return buffer.getvalue()


def mp3_bytes_to_pcm(mp3_bytes, target_sample_rate=8000):
    audio = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
    audio = audio.set_frame_rate(target_sample_rate).set_channels(1).set_sample_width(2)
    return audio.raw_data


@lru_cache(maxsize=32)
def _resample_fir(up, down):
    """resample_poly's default kaiser design, cached per ratio; it applies its own up scaling."""
    max_rate = max(up, down)
    return scipy.signal.firwin(20 * max_rate + 1, 1.0 / max_rate, window=("kaiser", 5.0)).astype(np.float32)


def resample(audio_bytes, target_sample_rate, format="mp3", pcm_channels=1, original_sample_rate=None):
    """
    Resample audio bytes

    Args:
        audio_bytes: Audio data as bytes
        target_sample_rate: Target sample rate
        format: Audio format ('wav', 'mp3', 'pcm', etc.)
        original_sample_rate: Required if format='pcm'
        pcm_channels: Number of channels for PCM (default: 1 mono)
    """
    # Handle PCM separately
    if format == "pcm":
        if original_sample_rate is None:
            raise ValueError("original_sample_rate must be provided for PCM format")
        if original_sample_rate == target_sample_rate:
            return audio_bytes
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        if pcm_channels > 1:
            audio_array = audio_array.reshape(-1, pcm_channels)
        g = math.gcd(original_sample_rate, target_sample_rate)
        up, down = target_sample_rate // g, original_sample_rate // g
        resampled = scipy.signal.resample_poly(audio_array, up, down, axis=0, window=_resample_fir(up, down))
        return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()

    # Handle other formats (wav, mp3, etc.) via pydub
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=format)
    if audio.frame_rate == target_sample_rate:
        return audio_bytes
    logger.info(f"Resampling from {audio.frame_rate} to {target_sample_rate}")
    audio = audio.set_frame_rate(target_sample_rate)
    buffer = io.BytesIO()
    audio.export(buffer, format="wav")
    return buffer.getvalue()


class StreamingPcmResampler:
    """resample(format="pcm") for audio arriving in pieces: output equals resampling the whole stream,
    so piece edges don't click. flush() emits the held tail and resets the stream. reset() alone discards it."""

    def __init__(self, original_sample_rate, target_sample_rate):
        divisor = math.gcd(original_sample_rate, target_sample_rate)
        self.up = target_sample_rate // divisor
        self.down = original_sample_rate // divisor
        # Same rate passes through; firwin rejects the 1:1 design.
        self.window = _resample_fir(self.up, self.down) if self.up != self.down else None
        # Input samples on each side of an output sample that the filter reads.
        self.margin = math.ceil((len(self.window) // 2) / self.up) + 1 if self.window is not None else 0
        self.reset()

    def reset(self):
        self.history = np.zeros(0, dtype=np.float32)
        # Absolute input index of history[0]; kept a multiple of down so outputs land on whole indices.
        self.history_start = 0
        self.next_output = 0

    def flush(self):
        """Finish the stream with zero padding, returning only samples due for real input."""
        input_samples = self.history_start + len(self.history)
        remaining = (input_samples * self.up + self.down - 1) // self.down - self.next_output
        tail = self.process(bytes(2 * self.margin))[: 2 * remaining] if remaining > 0 else b""
        self.reset()
        return tail

    def process(self, pcm_bytes):
        if self.up == self.down:
            return pcm_bytes
        incoming = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        buffered = np.concatenate((self.history, incoming))
        buffered_end = self.history_start + len(buffered)

        # Output m sits at input m*down/up; it is final once margin input samples follow it.
        ready = buffered_end - self.margin
        end = (ready * self.up) // self.down + 1 if ready >= 0 else 0
        end = max(end, self.next_output)

        offset = self.history_start * self.up // self.down
        resampled = scipy.signal.resample_poly(buffered, self.up, self.down, window=self.window)
        out = resampled[self.next_output - offset : end - offset]
        self.next_output = end

        keep_from = (self.next_output * self.down - self.margin * self.up) // (self.up * self.down) * self.down
        keep_from = max(keep_from, self.history_start)
        self.history = buffered[keep_from - self.history_start :]
        self.history_start = keep_from
        return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def normalized_similarity(first: str, second: str) -> float:
    """Similarity in [0,1] over whitespace-collapsed, case-folded text."""
    first = " ".join((first or "").split()).casefold()
    second = " ".join((second or "").split()).casefold()
    if not first or not second:
        return 0.0
    return difflib.SequenceMatcher(None, first, second).ratio()


def restates_previous_text(previous: str, current: str, similarity_threshold: float) -> bool:
    """True when `current` re-states `previous` rather than adding something new.

    A re-finalized ASR turn grows its predecessor, so a prefix match is the signal."""
    first = " ".join((previous or "").split()).casefold()
    second = " ".join((current or "").split()).casefold()
    if not first or not second:
        return False
    if second.startswith(first):
        return True
    return normalized_similarity(first, second) >= similarity_threshold


def echoes_text(heard: str, spoken: str | None) -> bool:
    """True when `heard` is a stretch of `spoken` coming back, such as the agent's own audio transcribed as the caller.

    At least 4 heard words, 80% of them matching `spoken` in order, within a stretch at most 1.5 times as long, so a
    caller who answers in a few words, or uses words scattered across `spoken`, is not taken for an echo."""
    heard_words = [word.casefold() for word in word_tokens(heard)]
    spoken_words = [word.casefold() for word in word_tokens(spoken or "")]
    if len(heard_words) < 4 or not spoken_words:
        return False
    matcher = difflib.SequenceMatcher(None, heard_words, spoken_words, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    if sum(block.size for block in blocks) < 0.8 * len(heard_words):
        return False
    return blocks[-1].b + blocks[-1].size - blocks[0].b <= 1.5 * len(heard_words)


def get_synth_audio_format(audio_bytes):
    # input to this can be WAV or PCM
    try:
        audio_buffer = io.BytesIO(audio_bytes)
        with wave.open(audio_buffer, "rb") as wav_file:
            return "wav"
    except wave.Error:
        return "pcm"


def merge_wav_bytes(wav_files_bytes):
    combined = AudioSegment.empty()
    for wav_bytes in wav_files_bytes:
        file_like_object = io.BytesIO(wav_bytes)

        audio_segment = AudioSegment.from_file(file_like_object, format="wav")
        combined += audio_segment

    buffer = io.BytesIO()
    combined.export(buffer, format="wav")
    return buffer.getvalue()


def calculate_audio_duration(size_bytes, sampling_rate, bit_depth=16, channels=1, format="wav"):
    # "ulaw" is the same 1-byte-per-sample encoding as "mulaw"; both spellings are in use.
    bytes_per_sample = 1 if format in ("mulaw", "ulaw") else (bit_depth / 8) * channels
    total_samples = size_bytes / bytes_per_sample
    duration_seconds = total_samples / sampling_rate
    return duration_seconds


# MPEG audio Layer III bitrates (kbps) by bitrate index, for MPEG-1 and for MPEG-2/2.5.
MP3_BITRATES_KBPS = (
    (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0),
    (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0),
)
# Sample rates (Hz) by the header's version bits (3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5) and rate index.
MP3_SAMPLE_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


def mp3_duration_s(data: bytes) -> float | None:
    """Seconds of MP3 audio in data, from the bitrate in its first Layer III frame header: exact for the
    constant-bitrate MP3 TTS providers return, approximate for variable bitrate. None when no frame is found."""
    start = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        start = 10 + ((data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F))
    for i in range(start, len(data) - 3):
        if data[i] != 0xFF or data[i + 1] & 0xE0 != 0xE0:
            continue
        version, layer = (data[i + 1] >> 3) & 0x3, (data[i + 1] >> 1) & 0x3
        bitrate_index, rate_index = data[i + 2] >> 4, (data[i + 2] >> 2) & 0x3
        if version == 1 or layer != 1 or bitrate_index in (0, 15) or rate_index == 3:
            continue
        bitrate = MP3_BITRATES_KBPS[0 if version == 3 else 1][bitrate_index] * 1000
        frame_bytes = (144 if version == 3 else 72) * bitrate // MP3_SAMPLE_RATES[version][rate_index]
        following = i + frame_bytes + ((data[i + 2] >> 1) & 0x1)
        # A sync pattern inside audio data is not a frame: the next frame must start where this one ends.
        if following + 1 < len(data) and (data[following] != 0xFF or data[following + 1] & 0xE0 != 0xE0):
            continue
        return (len(data) - i) * 8 / bitrate
    return None


def create_empty_wav_file(duration_seconds, sampling_rate=24000):
    total_frames = duration_seconds * sampling_rate
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sampling_rate)
        wav_file.setnframes(total_frames)
        wav_file.writeframes(b"\x00" * total_frames * 2)
    wav_io.seek(0)
    return wav_io


"""
Message type
1. Component
2. Request/Response
3. conversation_leg_id
4. data
5. num_input_tokens
6. num_output_tokens 
7. num_characters 
8. is_final
9. engine
"""


_LLM_LOG_COMPONENTS = (
    LogComponent.LLM,
    LogComponent.LLM_HANGUP,
    LogComponent.LLM_VOICEMAIL,
    LogComponent.LLM_LANGUAGE_DETECTION,
    LogComponent.LLM_LANGUAGE_SWITCH,
)
# Components whose rows carry token or character counts.
_USAGE_LOG_COMPONENTS = frozenset(
    (*_LLM_LOG_COMPONENTS, LogComponent.GRAPH_ROUTING, LogComponent.S2S, LogComponent.SYNTHESIZER)
)
# Metadata keys that hold usage, S2SUsage.modality_split's among them; the rest is trace detail.
_USAGE_METADATA_KEYS = frozenset(
    {
        "reasoning_tokens",
        "cached_tokens",
        "usage_source",
        "input_audio_tokens",
        "input_text_tokens",
        "output_audio_tokens",
        "output_text_tokens",
    }
)


@contextmanager
def collect_usage_rows(run_id):
    """Yield a list that gathers run_id's token- and character-bearing request-log rows until the block exits."""
    rows = []
    _usage_rows[run_id] = rows
    try:
        yield rows
    finally:
        if _usage_rows.get(run_id) is rows:
            del _usage_rows[run_id]


def _request_log_row(message, usage_only=False):
    """message as a request-log row in CSV column order; usage_only leaves out Data and non-usage metadata."""
    component_details = [None, None, None, None, None]
    message_data = message.get("data", "")
    if message_data is None:
        message_data = ""
    data = None if usage_only else message_data

    row = [
        message["time"],
        message["component"],
        message["direction"],
        message["leg_id"],
        message["sequence_id"],
        message["model"],
    ]
    metadata = {}
    if message["component"] in _LLM_LOG_COMPONENTS:
        # ensure_ascii=False so non-Latin scripts (Hindi/Telugu/…) stay readable in the trace
        # Data column instead of rendering as \uXXXX escapes.
        if not usage_only and isinstance(message_data, dict):
            data = json.dumps(message_data, ensure_ascii=False)
        component_details = [
            data,
            message.get("input_tokens", 0),
            message.get("output_tokens", 0),
            None,
            message.get("latency", None),
            message["cached"],
            None,
            None,
        ]
        metadata = message.get("llm_metadata", {})
    elif message["component"] == LogComponent.TRANSCRIBER:
        component_details = [
            data,
            None,
            None,
            None,
            message.get("latency", None),
            False,
            message.get("is_final", False),
            None,
        ]
        metadata = message.get("transcriber_metadata", {})
    elif message["component"] == LogComponent.SYNTHESIZER:
        component_details = [
            data,
            None,
            None,
            len(message_data),
            message.get("latency", None),
            message["cached"],
            None,
            message["engine"],
        ]
        metadata = message.get("synthesizer_metadata", {})
    elif message["component"] == LogComponent.CHAT_MESSAGE:
        component_details = [data, None, None, None, None, False, None, None]
    elif message["component"] == LogComponent.VOICE_TEXT:
        # No character count: billing splits text-to-speech usage by the synthesizer rows alone.
        component_details = [data, None, None, None, None, False, None, message.get("engine")]
    elif message["component"] == LogComponent.FUNCTION_CALL:
        component_details = [data, None, None, None, message.get("latency", None), None, None, None]
        metadata = message.get("function_call_metadata", {})
    elif message["component"] == LogComponent.GRAPH_ROUTING:
        component_details = [
            data,
            message.get("input_tokens", 0),
            message.get("output_tokens", 0),
            None,
            message.get("latency", None),
            False,
            None,
            None,
        ]
        metadata = message.get("graph_routing_metadata", {})
    elif message["component"] == LogComponent.S2S:
        component_details = [
            data,
            message.get("input_tokens", 0),
            message.get("output_tokens", 0),
            None,
            message.get("latency", None),
            False,
            None,
            None,
        ]
        metadata = message.get("s2s_metadata", {})
    elif message["component"] == LogComponent.ERROR:
        component_details = [data, None, None, None, message.get("latency", None), False, None, None]
        metadata = message.get("error_metadata", {})
    elif message["component"] == LogComponent.WARNING:
        component_details = [data, None, None, None, message.get("latency", None), False, None, None]
        metadata = message.get("warning_metadata", {})

    if usage_only and isinstance(metadata, dict):
        metadata = {key: value for key, value in metadata.items() if key in _USAGE_METADATA_KEYS}
    metadata_str = None
    if metadata:
        metadata_str = json.dumps(metadata, ensure_ascii=False)
    return row + component_details + [metadata_str]


async def write_request_logs(message, run_id):
    row = _request_log_row(message)
    header = "Time,Component,Direction,Leg ID,Sequence ID,Model,Data,Input Tokens,Output Tokens,Characters,Latency,Cached,Final Transcript,Engine,Metadata\n"
    log_string = ",".join(['"' + str(item).replace('"', '""') + '"' if item is not None else "" for item in row]) + "\n"
    log_file_path = f"{_LOG_DIR}/{run_id}.csv"
    if run_id not in _log_header_written:
        _log_header_written.add(run_id)
        write_header = not os.path.exists(log_file_path)
    else:
        write_header = False

    async with aiofiles.open(log_file_path, mode="a") as log_file:
        if write_header:
            await log_file.write(header + log_string)
        else:
            await log_file.write(log_string)


async def save_audio_file_to_s3(conversation_recording, sampling_rate=24000, assistant_id=None, run_id=None):
    last_frame_end_time = conversation_recording["output"][0]["start_time"]
    logger.info(f"LENGTH OF OUTPUT AUDIO {len(conversation_recording['output'])}")
    initial_gap = (last_frame_end_time - conversation_recording["metadata"]["started"]) * 1000
    logger.info(f"Initial gap {initial_gap}")
    combined_audio = AudioSegment.silent(duration=initial_gap, frame_rate=sampling_rate)
    for i, frame in enumerate(conversation_recording["output"]):
        frame_start_time = frame["start_time"]
        logger.info(
            f"Processing frame {i}, fram start time = {last_frame_end_time}, frame start time= {frame_start_time}"
        )
        if last_frame_end_time < frame_start_time:
            gap_duration_samples = frame_start_time - last_frame_end_time
            silence = AudioSegment.silent(duration=gap_duration_samples * 1000, frame_rate=sampling_rate)
            combined_audio += silence
        last_frame_end_time = frame_start_time + frame["duration"]
        frame_as = AudioSegment.from_file(io.BytesIO(frame["data"]), format="wav")
        combined_audio += frame_as

    webm_segment = AudioSegment.from_file(io.BytesIO(conversation_recording["input"]["data"]))
    wav_bytes = io.BytesIO()
    webm_segment.export(wav_bytes, format="wav")
    wav_bytes.seek(0)  # Reset the pointer to the start
    waveform, sample_rate = torchaudio.load(wav_bytes)
    resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=sampling_rate)
    downsampled_waveform = resampler(waveform)
    torchaudio_wavio = io.BytesIO()
    torchaudio.save(torchaudio_wavio, downsampled_waveform, sampling_rate, format="wav")
    audio_segment_bytes = io.BytesIO()
    combined_audio.export(audio_segment_bytes, format="wav")
    audio_segment_bytes.seek(0)
    waveform_audio_segment, sample_rate = torchaudio.load(audio_segment_bytes)

    if waveform_audio_segment.shape[0] > 1:
        waveform_audio_segment = waveform_audio_segment[:1, :]

    # Adjust shapes to be [1, N] if not already
    downsampled_waveform = (
        downsampled_waveform.unsqueeze(0) if downsampled_waveform.dim() == 1 else downsampled_waveform
    )
    waveform_audio_segment = (
        waveform_audio_segment.unsqueeze(0) if waveform_audio_segment.dim() == 1 else waveform_audio_segment
    )

    # Ensure both waveforms have the same length
    max_length = max(downsampled_waveform.size(1), waveform_audio_segment.size(1))
    downsampled_waveform_padded = torch.nn.functional.pad(
        downsampled_waveform, (0, max_length - downsampled_waveform.size(1))
    )
    waveform_audio_segment_padded = torch.nn.functional.pad(
        waveform_audio_segment, (0, max_length - waveform_audio_segment.size(1))
    )
    stereo_waveform = torch.cat((downsampled_waveform_padded, waveform_audio_segment_padded), 0)

    # Verify the stereo waveform shape is [2, M]
    assert stereo_waveform.shape[0] == 2, "Stereo waveform should have 2 channels."
    key = f"{assistant_id + run_id}.wav"

    audio_buffer = io.BytesIO()
    torchaudio.save(audio_buffer, stereo_waveform, 24000, format="wav")
    audio_buffer.seek(0)

    logger.info(f"Storing in {RECORDING_BUCKET_URL}{key}")
    await store_file(bucket_name=RECORDING_BUCKET_NAME, file_key=key, file_data=audio_buffer, content_type="wav")

    return f"{RECORDING_BUCKET_URL}{key}"


def list_number_of_wav_files_in_directory(directory):
    count = 0
    for filename in os.listdir(directory):
        if filename.endswith(".mp3") or filename.endswith(".wav") or filename.endswith(".ogg"):
            count += 1
    return count


def get_file_names_in_directory(directory):
    return os.listdir(directory)


def format_error_message(component, provider, error_str):
    """Map technical error strings to customer-friendly messages for CSV trace data."""
    try:
        display = LogComponent(component).display_name
    except ValueError:
        display = component
    provider_str = f" ({provider})" if provider and provider != "-" else ""
    err_lower = error_str.lower() if error_str else ""

    if any(marker in err_lower for marker in CONTENT_POLICY_ERROR_MARKERS):
        return "Content policy violation - response blocked by safety filter"
    if "timeout" in err_lower:
        return f"{display} service{provider_str} connection timed out"
    if (
        "auth" in err_lower
        or "401" in err_lower
        or "invalid api key" in err_lower
        or "incorrect api key" in err_lower
        or "invalid_api_key" in err_lower
    ):
        return f"{display} service{provider_str} authentication failed - please check API key"
    if "rate limit" in err_lower or "429" in err_lower or "too many requests" in err_lower:
        return f"{display} service{provider_str} rate limit exceeded - too many requests"
    if "permission" in err_lower or "403" in err_lower:
        return f"{display} service{provider_str} permission denied"
    if "not found" in err_lower or "404" in err_lower:
        return f"{display} service{provider_str} resource not found"
    if "connection closed" in err_lower or "connection reset" in err_lower or "connectionclosed" in err_lower:
        return f"{display} service{provider_str} disconnected unexpectedly"
    if "connection" in err_lower:
        return f"{display} service{provider_str} connection error"

    # Truncate long error messages for readability
    truncated = error_str[:200] if len(error_str) > 200 else error_str
    return f"{display} service{provider_str} error: {truncated}"


def convert_to_request_log(
    message,
    meta_info,
    model,
    component=LogComponent.TRANSCRIBER,
    direction=LogDirection.RESPONSE,
    is_cached=False,
    engine=None,
    run_id=None,
    input_tokens=None,
    output_tokens=None,
    reasoning_tokens=None,
    cached_tokens=None,
    reasoning_content=None,
    ts=None,
    latency=None,
    tool_name=None,
):
    log = dict()
    log["direction"] = direction.value if isinstance(direction, Enum) else direction
    log["data"] = message
    log["leg_id"] = meta_info["request_id"] if "request_id" in meta_info else "-"
    # ts (epoch seconds) stamps the row when the event happened rather than when it is logged —
    # callers that log after the fact (LLM response, graph routing request) must pass it.
    log["time"] = (datetime.fromtimestamp(ts) if ts else datetime.now()).strftime("%Y-%m-%d %H:%M:%S.%f")
    log["component"] = component.value if isinstance(component, Enum) else component
    log["sequence_id"] = meta_info.get("sequence_id", None)
    log["model"] = model
    log["cached"] = is_cached
    log["is_final"] = False
    match component:
        case LogComponent.LLM:
            log["latency"] = meta_info.get("llm_latency", None) if direction == LogDirection.RESPONSE else None
            log["llm_metadata"] = meta_info.get("llm_metadata", None)
            if direction == LogDirection.RESPONSE:
                log["input_tokens"] = input_tokens or 0
                log["output_tokens"] = output_tokens or 0
                llm_metadata = log.get("llm_metadata") or {}
                if not isinstance(llm_metadata, dict):
                    llm_metadata = {}
                if reasoning_tokens:
                    llm_metadata["reasoning_tokens"] = reasoning_tokens
                if cached_tokens:
                    llm_metadata["cached_tokens"] = cached_tokens
                if reasoning_content:
                    llm_metadata["reasoning_content"] = reasoning_content
                llm_metadata["usage_source"] = (
                    UsageSource.API_REPORTED.value
                    if (input_tokens is not None or output_tokens is not None)
                    else UsageSource.ESTIMATED.value
                )
                log["llm_metadata"] = llm_metadata
        case LogComponent.S2S:
            log["latency"] = meta_info.get("s2s_latency", None) if direction == LogDirection.RESPONSE else None
            if direction == LogDirection.RESPONSE:
                log["input_tokens"] = input_tokens or 0
                log["output_tokens"] = output_tokens or 0
                # Audio and text are priced apart, so the split has to survive to billing.
                s2s_metadata = dict(meta_info.get("s2s_usage") or {})
                if cached_tokens:
                    s2s_metadata["cached_tokens"] = cached_tokens
                s2s_metadata["usage_source"] = (
                    UsageSource.API_REPORTED.value
                    if (input_tokens is not None or output_tokens is not None)
                    else UsageSource.ESTIMATED.value
                )
                log["s2s_metadata"] = s2s_metadata
        case LogComponent.SYNTHESIZER:
            log["latency"] = meta_info.get("synthesizer_latency", None) if direction == LogDirection.RESPONSE else None
        case LogComponent.TRANSCRIBER:
            log["latency"] = meta_info.get("transcriber_latency", None) if direction == LogDirection.RESPONSE else None
            if "is_final" in meta_info and meta_info["is_final"]:
                log["is_final"] = True
        case LogComponent.CHAT_MESSAGE:
            log["latency"] = None
        case LogComponent.FUNCTION_CALL:
            log["latency"] = None
            if tool_name:
                log["function_call_metadata"] = {"tool_name": tool_name}
        case LogComponent.WARNING | LogComponent.ERROR:
            log["latency"] = None
            if tool_name:
                key = "error_metadata" if component == LogComponent.ERROR else "warning_metadata"
                log[key] = {"tool_name": tool_name}
        case LogComponent.GRAPH_ROUTING:
            log["latency"] = None
            if direction == LogDirection.RESPONSE:
                log["input_tokens"] = input_tokens or 0
                log["output_tokens"] = output_tokens or 0
                graph_routing_metadata = dict(meta_info.get("llm_metadata") or {})
                if reasoning_tokens:
                    graph_routing_metadata["reasoning_tokens"] = reasoning_tokens
                if cached_tokens:
                    graph_routing_metadata["cached_tokens"] = cached_tokens
                graph_routing_metadata["usage_source"] = (
                    UsageSource.API_REPORTED.value
                    if (input_tokens is not None or output_tokens is not None)
                    else UsageSource.ESTIMATED.value
                )
                log["graph_routing_metadata"] = graph_routing_metadata
            else:
                log["graph_routing_metadata"] = meta_info.get("llm_metadata", {})
        case (
            LogComponent.LLM_HANGUP
            | LogComponent.LLM_VOICEMAIL
            | LogComponent.LLM_LANGUAGE_DETECTION
            | LogComponent.LLM_LANGUAGE_SWITCH
        ):
            log["latency"] = meta_info.get("llm_latency", None) if direction == LogDirection.RESPONSE else None
            if direction == LogDirection.RESPONSE:
                log["input_tokens"] = input_tokens or 0
                log["output_tokens"] = output_tokens or 0
                llm_metadata = {}
                if reasoning_tokens:
                    llm_metadata["reasoning_tokens"] = reasoning_tokens
                if cached_tokens:
                    llm_metadata["cached_tokens"] = cached_tokens
                llm_metadata["usage_source"] = (
                    UsageSource.API_REPORTED.value
                    if (input_tokens is not None or output_tokens is not None)
                    else UsageSource.ESTIMATED.value
                )
                log["llm_metadata"] = llm_metadata
    # Explicit latency (seconds) wins over the meta_info lookups above.
    if latency is not None:
        log["latency"] = latency
    log["engine"] = engine
    usage_rows = _usage_rows.get(run_id)
    if usage_rows is not None and log["component"] in _USAGE_LOG_COMPONENTS:
        # Strings, as a CSV reader returns them, so these rows read exactly like the request-log file's.
        usage_rows.append(["" if value is None else str(value) for value in _request_log_row(log, usage_only=True)])
    asyncio.create_task(write_request_logs(log, run_id))


async def process_task_cancellation(asyncio_task, task_name):
    if asyncio_task is not None:
        try:
            asyncio_task.cancel()
            await asyncio_task
        except asyncio.CancelledError:
            logger.info(f"{task_name} has been successfully cancelled.")
        except Exception as e:
            logger.warning(f"Error cancelling {task_name}: {e}")


def get_date_time_from_timezone(timezone):
    now = datetime.now(timezone)
    dt = now.strftime("%A, %B %d, %Y")
    ts = now.strftime("%I:%M:%S %p")
    return dt, ts


def select_message_by_language(message_config: Union[str, dict], detected_language: Optional[str] = None) -> str:
    """Select message by detected language, fallback to 'en'."""
    if isinstance(message_config, str):
        return message_config

    if isinstance(message_config, dict):
        lang_value = message_config.get(detected_language)
        if lang_value and lang_value.strip():
            return lang_value

        en_value = message_config.get("en")
        if en_value and en_value.strip():
            return en_value

        return next((v for v in message_config.values() if v and v.strip()), "")
    return ""


def static_start_node(task: dict) -> Optional[dict]:
    """A graph agent task's start node, when that node is static."""
    llm_agent = (task.get("tools_config") or {}).get("llm_agent") or {}
    if llm_agent.get("agent_type") != "graph_agent":
        return None
    llm_config = llm_agent.get("llm_config") or {}
    start_node_id = llm_config.get("current_node_id")
    start_node = next((n for n in llm_config.get("nodes") or [] if n.get("id") == start_node_id), None)
    return start_node if start_node and start_node.get("node_type") == NodeType.STATIC else None


_HOSTNAME_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def model_endpoint(template: str, model) -> str:
    """A server's endpoint for one model: `{model}` takes a hostname label in the host, one escaped segment in the path."""
    if "{model}" not in template:
        return template
    model = model if isinstance(model, str) else ""
    if "{model}" not in urlsplit(template).netloc:
        return template.replace("{model}", url_part(model))
    if not _HOSTNAME_LABEL.fullmatch(model):
        raise ValueError(f"model {model!r} is not a valid model name")
    return template.replace("{model}", model)


# Bolna's language codes that differ from ISO 639-1.
_ISO_LANGUAGE = {"od": "or"}


def primary_language_code(language) -> Optional[str]:
    """ "hi-IN" or "hi_IN" to the ISO 639-1 "hi" speech servers expect; None for a blank or a non-string."""
    if not isinstance(language, str) or not language.strip():
        return None
    primary = re.split(r"[-_]", language.strip().lower(), maxsplit=1)[0]
    return _ISO_LANGUAGE.get(primary, primary)


def message_language_key(language: Optional[str]) -> Optional[str]:
    """The key a language-keyed message is stored under: "hi-IN" and "multi-hi" both read "hi"."""
    parts = (language or "").split("-")
    return (parts[1] if parts[0] == "multi" and len(parts) > 1 else parts[0]) or None


def static_node_message(node: dict, language: Optional[str] = None) -> str:
    """A static node's message in a transcriber language, keyed as message_language_key reads it."""
    return select_message_by_language(node.get("static_message"), message_language_key(language))


def graph_opening_language(task: dict) -> Optional[str]:
    """The language a graph call opens in: the one call setup pinned when it rendered the opening audio,
    otherwise the transcriber's starting language."""
    tools_config = task.get("tools_config") or {}
    llm_config = (tools_config.get("llm_agent") or {}).get("llm_config") or {}
    transcriber = tools_config.get("transcriber") or {}
    return llm_config.get("opening_language") or message_language_key(
        transcriber.get("active") or transcriber.get("language")
    )


def graph_opening_node(task: dict) -> Optional[dict]:
    """The static start node that opens the call in place of the welcome message: only on a call whose
    graph config sets static_start_opening, and only when the node has a message to say."""
    llm_config = ((task.get("tools_config") or {}).get("llm_agent") or {}).get("llm_config") or {}
    if not llm_config.get("static_start_opening"):
        return None
    node = static_start_node(task)
    return node if node and static_node_message(node, graph_opening_language(task)).strip() else None


def graph_opening_message(agent_config: dict) -> str:
    """The line an agent opens the call with: its graph opening node's message when it has one, otherwise
    its welcome message. The runtime and the call-setup pre-render both resolve it here so the audio and
    the transcript carry one text."""
    tasks = agent_config.get("tasks") or []
    node = graph_opening_node(tasks[0]) if tasks else None
    if node:
        return static_node_message(node, graph_opening_language(tasks[0]))
    return agent_config.get("agent_welcome_message") or ""


def has_non_english_variants(message_config: Union[str, dict]) -> bool:
    """Check if dict has non-'en' languages."""
    return (
        isinstance(message_config, dict)
        and len(message_config) > 0
        and (len(message_config) > 1 or "en" not in message_config)
    )


def pcm_to_ulaw(pcm_bytes):
    """
    Convert PCM audio (16-bit signed linear) to ulaw format.
    PCM is int16 samples, ulaw is 8-bit compressed format.
    """

    # audioop.lin2ulaw expects 16-bit PCM and returns 8-bit ulaw
    ulaw_bytes = audioop.lin2ulaw(pcm_bytes, 2)  # 2 = sample width in bytes (16-bit)
    return ulaw_bytes


def ulaw_to_pcm(ulaw_bytes):
    """Convert 8-bit ulaw audio to 16-bit signed linear PCM."""
    return audioop.ulaw2lin(ulaw_bytes, 2)  # 2 = sample width in bytes (16-bit)


def decode_audio_segment(audio, rate_hint=8000, format_hint=""):
    """base64/WAV/raw PCM → AudioSegment; undecodable containers → None."""
    import base64

    if isinstance(audio, str):
        audio = base64.b64decode(audio)
    try:
        # Explicit format for WAV takes pydub's native reader — no ffprobe/ffmpeg.
        return AudioSegment.from_file(io.BytesIO(audio), format="wav" if audio[:4] == b"RIFF" else None)
    except Exception:
        if (
            audio[:3] == b"ID3"
            or audio[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
            or audio[:4] in (b"OggS", b"fLaC")
        ):
            return None
        # Headerless audio: trust the caller's declared rate/format.
        if "law" in str(format_hint or ""):
            audio = audioop.ulaw2lin(audio, 2)
        return AudioSegment(data=audio, sample_width=2, frame_rate=int(rate_hint or 8000), channels=1)


def audio_to_mulaw8k(audio, rate_hint=8000, format_hint=""):
    """One-shot synth output → mono 16-bit 8kHz mu-law, or None if undecodable."""
    segment = decode_audio_segment(audio, rate_hint, format_hint)
    if segment is None:
        return None
    segment = segment.set_frame_rate(8000).set_channels(1).set_sample_width(2)
    return pcm_to_ulaw(segment.raw_data)


def audio_to_pcm(audio, *, target_sample_rate, rate_hint=8000, format_hint=""):
    """→ mono 16-bit PCM, or None. Keyword-only: the sibling's 2nd arg is the SOURCE rate."""
    segment = decode_audio_segment(audio, rate_hint, format_hint)
    if segment is None:
        return None
    return segment.set_frame_rate(int(target_sample_rate)).set_channels(1).set_sample_width(2).raw_data


def soniox_ws_url(host):
    """Soniox realtime WS endpoint — single source of truth for transcriber + LID tap."""
    protocol = os.getenv("SONIOX_HOST_PROTOCOL", "wss")
    return f"{protocol}://{host}/transcribe-websocket"


def resolve_soniox_endpoints(regions, transcriber_key=None):
    """The regions, in order, whose key is in env, else the env host; a customer key always uses the env host."""
    if regions and not transcriber_key:
        endpoints = [
            {"label": region, "host": SONIOX_REGION_HOSTS[region], "api_key": api_key}
            for region in regions
            if region in SONIOX_REGION_HOSTS and (api_key := os.getenv(f"SONIOX_{region.upper()}_API_KEY"))
        ]
        if endpoints:
            return endpoints
    return [
        {
            "label": "default",
            "host": os.getenv("SONIOX_HOST", SONIOX_WEBSOCKET_HOST),
            "api_key": transcriber_key or os.getenv("SONIOX_API_KEY"),
        }
    ]


def build_soniox_config(model, audio_format, sample_rate, **extras):
    """Soniox first-frame config — shared by transcriber + LID tap. Auth rides in the
    connect-time Authorization header, not here. extras merge on top (language_hints, context, endpoint tuning...)."""
    config = {
        "model": model,
        "audio_format": audio_format,
        "sample_rate": int(sample_rate),
        "num_channels": 1,
        "enable_endpoint_detection": True,
        "enable_language_identification": True,
    }
    config.update({k: v for k, v in extras.items() if v is not None})
    return config


def compute_function_pre_call_message(language, function_name, api_tool_pre_call_message):
    """Select pre-function call message with language support."""
    # Built-in tools that run silently — no audible filler. An agent's own update_memory tool keeps its message.
    if function_name == "switch_language" or (
        function_name == UPDATE_MEMORY_FUNCTION_NAME and not api_tool_pre_call_message
    ):
        return ""

    # No filler for end_call — LLM's textual response is the goodbye
    if function_name and function_name.startswith(END_CALL_FUNCTION_PREFIX):
        return None

    if function_name and function_name.startswith(TRANSFER_CALL_FUNCTION_PREFIX):
        default_message = TRANSFERING_CALL_FILLER
    else:
        default_message = PRE_FUNCTION_CALL_MESSAGE

    message_config = api_tool_pre_call_message if api_tool_pre_call_message else default_message
    return select_message_by_language(message_config, language)


def now_ms() -> float:
    return time.perf_counter() * 1000


def timestamp_ms() -> float:
    return time.time() * 1000


def clean_gemini_schema(schema):
    """Strip JSON Schema keys Gemini's proto-based Schema rejects.

    Both the Gemini LLM and the Live API refuse a function declaration carrying
    additionalProperties, and the Live API rejects the whole setup frame for it.
    """
    if not isinstance(schema, dict):
        return schema
    cleaned = {k: v for k, v in schema.items() if k != "additionalProperties"}
    for k, v in cleaned.items():
        if isinstance(v, dict):
            cleaned[k] = clean_gemini_schema(v)
        elif isinstance(v, list):
            cleaned[k] = [clean_gemini_schema(i) if isinstance(i, dict) else i for i in v]
    return cleaned


def structure_system_prompt(
    system_prompt,
    run_id,
    assistant_id,
    call_sid,
    context_data,
    timezone,
    is_web_based_call=False,
    language=None,
    primary_language=None,
):
    final_prompt = system_prompt
    default_variables = {"agent_id": assistant_id, "execution_id": run_id}

    if context_data is not None:
        enrich_context_with_time_variables(context_data, timezone)
        default_variables["agent_number"] = context_data.get("recipient_data", {}).get("agent_number")
        default_variables["user_number"] = context_data.get("recipient_data", {}).get("user_number")
        if primary_language:
            user_data = context_data.get("recipient_data", {})
            context_data.get("recipient_data", {}).update(user_data.get(primary_language, {}))

        if not is_web_based_call:
            final_prompt = update_prompt_with_context(system_prompt, context_data, language)

        # call_sid is deliberately NOT exposed as a prompt variable: the model would echo it
        # into spoken text (and into the required transfer_call call_sid arg), yet the real sid
        # is always injected server-side in __execute_function_call via get_call_sid(). Exposing
        # it only risks the agent reading the internal id aloud during a transfer.

        final_prompt = f"{final_prompt}\n\n## Call information:\n\n### Variables:\n"
        for k, v in default_variables.items():
            if v:
                final_prompt = f'{final_prompt}{k} is "{v}"\n'

    current_date, current_time = get_date_time_from_timezone(timezone)
    final_prompt = f"{final_prompt}\n{DATE_PROMPT.format(current_date, current_time, timezone)}"

    return final_prompt
