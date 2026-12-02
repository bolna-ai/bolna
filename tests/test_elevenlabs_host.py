"""A per-call ElevenLabs host is dialled only with a per-call key and only when it is an ElevenLabs API host."""

import asyncio
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pytest

import bolna.agent_manager.task_manager as tmmod
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.elevenlabs_host import elevenlabs_api_host
from bolna.providers import SUPPORTED_SYNTHESIZER_MODELS
from bolna.transcriber.elevenlabs_transcriber import ElevenLabsTranscriber
from tests.test_component_fallback_setup import recorder, setup_tm

CONFIGURED_HOST = "api.in.residency.elevenlabs.io"
GLOBAL_HOST = "api.elevenlabs.io"
RESIDENCY_HOST = "api.eu.residency.elevenlabs.io"

NOT_ELEVENLABS_HOSTS = [
    "evil.example",
    "api.elevenlabs.io.evil.example",
    "evil.example/api.elevenlabs.io",
    "evilapi.elevenlabs.io",
    "api.elevenlabs.io@evil.example",
    "evil.example@api.elevenlabs.io",
    "api.elevenlabs.io:8443",
    "api.elevenlabs.io/v1",
    "api.elevenlabs.io?x=1",
    "api.elevenlabs.io#x",
    "api.elevenlabs.io.",
    "API.ELEVENLABS.IO",
    "api.evil.example.residency.elevenlabs.io",
    "api..residency.elevenlabs.io",
    "api.in.residency.elevenlabs.io\n",
    " api.elevenlabs.io",
    "https://api.elevenlabs.io",
    "apixelevenlabs.io",
    ["api.elevenlabs.io"],
]


@pytest.fixture(autouse=True)
def configured_host(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_HOST", CONFIGURED_HOST)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "deployment-key")


def _synthesizer(model="eleven_turbo_v2_5", synthesizer_key="k", **kwargs):
    return SUPPORTED_SYNTHESIZER_MODELS["elevenlabs"](
        voice="George",
        voice_id="JBFqnCBsd6RMkjVDRZzb",
        model=model,
        caching=False,
        synthesizer_key=synthesizer_key,
        **kwargs,
    )


def _transcriber_host(transcriber_key="k", **kwargs):
    if transcriber_key is not None:
        kwargs["transcriber_key"] = transcriber_key
    transcriber = ElevenLabsTranscriber(
        telephony_provider="plivo",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        **kwargs,
    )
    return urlsplit(transcriber.get_elevenlabs_ws_url()).hostname


def _synthesizer_hosts(synth):
    return {urlsplit(synth.ws_url).hostname, urlsplit(synth.api_url).hostname}


@pytest.mark.parametrize("call_host", [GLOBAL_HOST, RESIDENCY_HOST])
def test_a_per_call_elevenlabs_host_wins_over_the_configured_one(call_host):
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {call_host}
    assert _transcriber_host(elevenlabs_host=call_host) == call_host


def test_the_dialogue_socket_dials_the_per_call_host():
    synth = _synthesizer(model="eleven_v3", elevenlabs_host=GLOBAL_HOST)
    assert _synthesizer_hosts(synth) == {GLOBAL_HOST}
    assert urlsplit(synth._socket_url("pcm_24000")).hostname == GLOBAL_HOST


@pytest.mark.parametrize("call_host", [None, ""])
def test_without_a_per_call_host_the_configured_one_is_used(call_host):
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _transcriber_host(elevenlabs_host=call_host) == CONFIGURED_HOST


def test_the_deployment_key_never_follows_a_per_call_host():
    synth = _synthesizer(synthesizer_key=None, elevenlabs_host=GLOBAL_HOST)
    assert _synthesizer_hosts(synth) == {CONFIGURED_HOST}
    assert _transcriber_host(transcriber_key=None, elevenlabs_host=GLOBAL_HOST) == CONFIGURED_HOST


@pytest.mark.parametrize("call_host", NOT_ELEVENLABS_HOSTS)
def test_a_per_call_host_that_is_not_an_elevenlabs_api_host_is_ignored(call_host):
    assert elevenlabs_api_host(call_host, "k") == CONFIGURED_HOST
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _synthesizer_hosts(_synthesizer(model="eleven_v3", elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _transcriber_host(elevenlabs_host=call_host) == CONFIGURED_HOST


def test_without_a_configured_host_the_global_one_is_used(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_HOST")
    assert elevenlabs_api_host("evil.example", "k") == GLOBAL_HOST
    assert elevenlabs_api_host(None, None) == GLOBAL_HOST


async def test_a_failed_connect_is_reported_as_the_transcriber_connection_error(monkeypatch):
    transcriber = ElevenLabsTranscriber(
        telephony_provider="plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), transcriber_key="k"
    )

    async def refuse():
        raise ConnectionError("handshake refused")

    async def no_toggle():
        return None

    monkeypatch.setattr(transcriber, "elevenlabs_connect", refuse)
    monkeypatch.setattr(transcriber, "toggle_connection", no_toggle)
    await transcriber.transcribe()
    assert transcriber.connection_error == "handshake refused"


def _elevenlabs_voice():
    return {
        "provider": "elevenlabs",
        "provider_config": {"voice": "George", "voice_id": "JBFqnCBsd6RMkjVDRZzb", "model": "eleven_turbo_v2_5"},
        "elevenlabs_host": GLOBAL_HOST,
    }


def _setup_synthesizer(monkeypatch, synthesizer, kwargs, provider_api_keys):
    monkeypatch.setattr(
        tmmod,
        "SUPPORTED_SYNTHESIZER_MODELS",
        {"cartesia": recorder([], "cartesia"), "elevenlabs": SUPPORTED_SYNTHESIZER_MODELS["elevenlabs"]},
    )
    pool = MagicMock()
    monkeypatch.setattr(tmmod, "SynthesizerPool", pool)
    tm = setup_tm(
        {
            "tools_config": {
                "transcriber": {"language": "en"},
                "synthesizer": synthesizer,
                "output": {"provider": "plivo"},
                "llm_agent": None,
            }
        },
        kwargs=kwargs,
        provider_api_keys=provider_api_keys,
    )
    tm.language = "en"
    TaskManager._TaskManager__setup_synthesizer.__get__(tm, TaskManager)()
    return pool.call_args.kwargs


# Without its own ElevenLabs key a leg runs on the deployment's key, which stays on the configured host.
ON_ITS_OWN_KEY = [({"elevenlabs": "customer-el-key"}, GLOBAL_HOST), ({"cartesia": "customer-ca-key"}, CONFIGURED_HOST)]


@pytest.mark.parametrize(("provider_api_keys", "host"), ON_ITS_OWN_KEY)
def test_a_fallback_voice_dials_the_per_call_host_only_on_its_own_key(monkeypatch, provider_api_keys, host):
    synthesizer = {
        "provider": "cartesia",
        "provider_config": {"voice": "Riya", "voice_id": "riya-id", "model": "sonic-3"},
        "fallbacks": [_elevenlabs_voice()],
    }
    pool_kwargs = _setup_synthesizer(
        monkeypatch, synthesizer, {"synthesizer_key": "customer-ca-key"}, provider_api_keys
    )

    (entry,) = pool_kwargs["fallbacks"]["en"]
    assert _synthesizer_hosts(entry.build()) == {host}


@pytest.mark.parametrize(("provider_api_keys", "host"), ON_ITS_OWN_KEY)
def test_a_language_voice_dials_the_per_call_host_only_on_its_own_key(monkeypatch, provider_api_keys, host):
    synthesizer = {"provider": "elevenlabs", "multilingual": {"en": _elevenlabs_voice()}}
    pool_kwargs = _setup_synthesizer(
        monkeypatch, synthesizer, {"synthesizer_key": "customer-ca-key"}, provider_api_keys
    )

    assert _synthesizer_hosts(pool_kwargs["synthesizers"]["en"]) == {host}


@pytest.mark.parametrize(("provider_api_keys", "host"), ON_ITS_OWN_KEY)
def test_a_fallback_transcriber_dials_the_per_call_host_only_on_its_own_key(monkeypatch, provider_api_keys, host):
    monkeypatch.setattr(
        tmmod,
        "SUPPORTED_TRANSCRIBER_PROVIDERS",
        {"deepgram": recorder([], "deepgram"), "elevenlabs": ElevenLabsTranscriber},
    )
    pool = MagicMock()
    monkeypatch.setattr(tmmod, "TranscriberPool", pool)
    fallback = {"provider": "elevenlabs", "model": "scribe_v2_realtime", "elevenlabs_host": GLOBAL_HOST}
    tm = setup_tm(
        {
            "tools_config": {
                "input": {"provider": "plivo"},
                "transcriber": {"provider": "deepgram", "model": "nova-3", "language": "en", "fallbacks": [fallback]},
            }
        },
        kwargs={"transcriber_key": "customer-dg-key"},
        provider_api_keys=provider_api_keys,
    )

    TaskManager._TaskManager__setup_transcriber.__get__(tm, TaskManager)()

    (entry,) = pool.call_args.kwargs["fallbacks"]["en"]
    assert urlsplit(entry.build().get_elevenlabs_ws_url()).hostname == host
