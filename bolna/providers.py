import os

from .synthesizer import (
    PollySynthesizer,
    ElevenlabsSynthesizer,
    ElevenlabsV3Synthesizer,
    OPENAISynthesizer,
    DeepgramSynthesizer,
    AzureSynthesizer,
    CartesiaSynthesizer,
    SmallestSynthesizer,
    SarvamSynthesizer,
    RimeSynthesizer,
    PixaSynthesizer,
    MayaSynthesizer,
    KalpaSynthesizer,
    GeminiSynthesizer,
    SonioxSynthesizer,
    NavanaSynthesizer,
)
from .transcriber import (
    DeepgramTranscriber,
    AzureTranscriber,
    SarvamTranscriber,
    AssemblyAITranscriber,
    GoogleTranscriber,
    PixaTranscriber,
    GladiaTranscriber,
    ElevenLabsTranscriber,
    SmallestTranscriber,
    OpenAITranscriber,
    SonioxTranscriber,
    GeminiTranscriber,
    RealtimeTranscriber,
    with_bell,
)
from .input_handlers import (
    DefaultInputHandler,
    TwilioInputHandler,
    ExotelInputHandler,
    PlivoInputHandler,
    VobizInputHandler,
    SipTrunkInputHandler,
    FreeSwitchInputHandler,
)
from .output_handlers import (
    DefaultOutputHandler,
    TwilioOutputHandler,
    ExotelOutputHandler,
    PlivoOutputHandler,
    VobizOutputHandler,
    SipTrunkOutputHandler,
    FreeSwitchOutputHandler,
)
from .llms import OpenAiLLM, LiteLLM, AzureLLM, GeminiLLM, BedrockLLM
from .s2s import GeminiLiveS2S, OpenAIRealtimeS2S
from .enums import TelephonyProvider, SynthesizerProvider, TranscriberProvider, LLMProvider, S2SProvider
from .constants import ELEVENLABS_DIALOGUE_MODEL_PREFIXES


def elevenlabs_synthesizer(**kwargs):
    """Dialogue-socket models go to the dialogue synthesizer, everything else to the original."""
    # `or ""` rather than a get() default: a stored config can carry an explicit null model.
    is_dialogue_model = (kwargs.get("model") or "").startswith(ELEVENLABS_DIALOGUE_MODEL_PREFIXES)
    cls = ElevenlabsV3Synthesizer if is_dialogue_model else ElevenlabsSynthesizer
    return cls(**kwargs)


def custom_synthesizer(**kwargs):
    """A customer's own TTS on the OpenAI synthesizer, at the endpoint the platform injects per call."""
    # Handed over as `endpoint` so an OpenAI leg in the same multilingual pool never picks up this URL.
    endpoint = kwargs.pop("synthesizer_base_url", None)
    if not endpoint:
        raise ValueError("custom TTS needs synthesizer_base_url")
    # An endpoint without auth still needs a key for the SDK; an explicit one keeps it off OPENAI_API_KEY.
    kwargs["synthesizer_key"] = kwargs.get("synthesizer_key") or "none"
    return OPENAISynthesizer(endpoint=endpoint, **kwargs)


def bolna_synthesizer(**kwargs):
    """Our own TTS on the OpenAI synthesizer, streamed, at the endpoint in the server's environment."""
    template = os.getenv("SPEECH_SYNTHESIZER_URL", "")
    if not template:
        raise ValueError("SPEECH_SYNTHESIZER_URL is not set")
    model = kwargs.get("model") or ""
    if "{model}" in template and not model:
        raise ValueError("bolna TTS needs a model to pick its server")
    endpoint = template.replace("{model}", model)
    kwargs["synthesizer_key"] = os.getenv("SPEECH_SYNTHESIZER_KEY") or "none"
    kwargs["voice"] = kwargs.pop("voice_id", None) or kwargs.get("voice")
    kwargs.pop("synthesizer_base_url", None)
    return OPENAISynthesizer(endpoint=endpoint, response_format="pcm", platform_endpoint=True, **kwargs)


SUPPORTED_SYNTHESIZER_MODELS = {
    SynthesizerProvider.POLLY.value: PollySynthesizer,
    SynthesizerProvider.ELEVENLABS.value: elevenlabs_synthesizer,
    SynthesizerProvider.OPENAI.value: OPENAISynthesizer,
    SynthesizerProvider.DEEPGRAM.value: DeepgramSynthesizer,
    SynthesizerProvider.AZURETTS.value: AzureSynthesizer,
    SynthesizerProvider.CARTESIA.value: CartesiaSynthesizer,
    SynthesizerProvider.SMALLEST.value: SmallestSynthesizer,
    SynthesizerProvider.SARVAM.value: SarvamSynthesizer,
    SynthesizerProvider.RIME.value: RimeSynthesizer,
    SynthesizerProvider.PIXA.value: PixaSynthesizer,
    SynthesizerProvider.MAYA.value: MayaSynthesizer,
    SynthesizerProvider.KALPA.value: KalpaSynthesizer,
    SynthesizerProvider.GEMINI.value: GeminiSynthesizer,
    SynthesizerProvider.SONIOX.value: SonioxSynthesizer,
    SynthesizerProvider.NAVANA.value: NavanaSynthesizer,
    SynthesizerProvider.CUSTOM.value: custom_synthesizer,
    SynthesizerProvider.BOLNA.value: bolna_synthesizer,
}


def bell_transcriber(telephony_provider, **kwargs):
    """Rabel's Bell around one of the streaming transcribers below: Deepgram unless bell_config names another."""
    config = kwargs.get("bell_config") or {}
    wrapped = (config.get("transcriber") if isinstance(config, dict) else getattr(config, "transcriber", None)) or (
        TranscriberProvider.DEEPGRAM.value
    )
    cls = SUPPORTED_TRANSCRIBER_PROVIDERS.get(wrapped)
    if cls is None or cls is bell_transcriber:
        raise ValueError(f"bell cannot wrap transcriber {wrapped!r}")
    return with_bell(cls)(telephony_provider, **kwargs)


SUPPORTED_TRANSCRIBER_PROVIDERS = {
    TranscriberProvider.DEEPGRAM.value: DeepgramTranscriber,
    TranscriberProvider.AZURE.value: AzureTranscriber,
    TranscriberProvider.SARVAM.value: SarvamTranscriber,
    TranscriberProvider.ASSEMBLY.value: AssemblyAITranscriber,
    TranscriberProvider.GOOGLE.value: GoogleTranscriber,
    TranscriberProvider.PIXA.value: PixaTranscriber,
    TranscriberProvider.GLADIA.value: GladiaTranscriber,
    TranscriberProvider.ELEVENLABS.value: ElevenLabsTranscriber,
    TranscriberProvider.SMALLEST.value: SmallestTranscriber,
    TranscriberProvider.OPENAI.value: OpenAITranscriber,
    TranscriberProvider.SONIOX.value: SonioxTranscriber,
    TranscriberProvider.GEMINI.value: GeminiTranscriber,
    TranscriberProvider.BOLNA.value: RealtimeTranscriber,
    TranscriberProvider.BELL.value: bell_transcriber,
}

# Backwards compatibility
SUPPORTED_TRANSCRIBER_MODELS = {"deepgram": DeepgramTranscriber}

SUPPORTED_LLM_PROVIDERS = {
    LLMProvider.OPENAI.value: OpenAiLLM,
    LLMProvider.COHERE.value: LiteLLM,
    LLMProvider.OLLAMA.value: LiteLLM,
    LLMProvider.DEEPINFRA.value: LiteLLM,
    LLMProvider.TOGETHER.value: LiteLLM,
    LLMProvider.FIREWORKS.value: LiteLLM,
    LLMProvider.AZURE_OPENAI.value: AzureLLM,
    LLMProvider.PERPLEXITY.value: LiteLLM,
    LLMProvider.VLLM.value: LiteLLM,
    LLMProvider.ANYSCALE.value: LiteLLM,
    LLMProvider.CUSTOM.value: OpenAiLLM,
    LLMProvider.OLA.value: OpenAiLLM,
    LLMProvider.GROQ.value: LiteLLM,
    LLMProvider.ANTHROPIC.value: LiteLLM,
    LLMProvider.DEEPSEEK.value: LiteLLM,
    LLMProvider.OPENROUTER.value: LiteLLM,
    LLMProvider.AZURE.value: AzureLLM,
    LLMProvider.GOOGLE.value: GeminiLLM,
    LLMProvider.BOLNA.value: OpenAiLLM,
    LLMProvider.SARVAM.value: OpenAiLLM,
    LLMProvider.BEDROCK.value: BedrockLLM,
}
SUPPORTED_INPUT_HANDLERS = {
    TelephonyProvider.DEFAULT.value: DefaultInputHandler,
    TelephonyProvider.TWILIO.value: TwilioInputHandler,
    TelephonyProvider.EXOTEL.value: ExotelInputHandler,
    TelephonyProvider.PLIVO.value: PlivoInputHandler,
    TelephonyProvider.VOBIZ.value: VobizInputHandler,
    TelephonyProvider.SIP_TRUNK.value: SipTrunkInputHandler,
    TelephonyProvider.FREESWITCH.value: FreeSwitchInputHandler,
}
SUPPORTED_INPUT_TELEPHONY_HANDLERS = {
    TelephonyProvider.TWILIO.value: TwilioInputHandler,
    TelephonyProvider.EXOTEL.value: ExotelInputHandler,
    TelephonyProvider.PLIVO.value: PlivoInputHandler,
    TelephonyProvider.VOBIZ.value: VobizInputHandler,
    TelephonyProvider.SIP_TRUNK.value: SipTrunkInputHandler,
}
SUPPORTED_OUTPUT_HANDLERS = {
    TelephonyProvider.DEFAULT.value: DefaultOutputHandler,
    TelephonyProvider.TWILIO.value: TwilioOutputHandler,
    TelephonyProvider.EXOTEL.value: ExotelOutputHandler,
    TelephonyProvider.PLIVO.value: PlivoOutputHandler,
    TelephonyProvider.VOBIZ.value: VobizOutputHandler,
    TelephonyProvider.SIP_TRUNK.value: SipTrunkOutputHandler,
    TelephonyProvider.FREESWITCH.value: FreeSwitchOutputHandler,
}
SUPPORTED_OUTPUT_TELEPHONY_HANDLERS = {
    TelephonyProvider.TWILIO.value: TwilioOutputHandler,
    TelephonyProvider.EXOTEL.value: ExotelOutputHandler,
    TelephonyProvider.PLIVO.value: PlivoOutputHandler,
    TelephonyProvider.VOBIZ.value: VobizOutputHandler,
    TelephonyProvider.SIP_TRUNK.value: SipTrunkOutputHandler,
}
SUPPORTED_S2S_PROVIDERS = {
    S2SProvider.OPENAI_REALTIME.value: OpenAIRealtimeS2S,
    S2SProvider.GEMINI_LIVE.value: GeminiLiveS2S,
}
