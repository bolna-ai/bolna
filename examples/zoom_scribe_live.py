"""Stream a microphone or mono PCM16 WAV to Zoom Scribe through Bolna."""

import argparse
import asyncio
import os
import wave
from getpass import getpass

from bolna.transcriber.zoom_scribe_transcriber import LOCALES, MULTILINGUAL, ZoomScribeTranscriber


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="auto", choices=["auto", "pro", *LOCALES])
    parser.add_argument("--wav", help="Replay a mono 16 kHz, 16-bit PCM WAV instead of recording")
    parser.add_argument("--seconds", type=int, default=30, help="Microphone duration (default 30)")
    parser.add_argument("--device", type=int, help="Microphone index from python -m sounddevice")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.wav and args.device is not None:
        parser.error("--device only applies to the microphone")
    return args


async def capture(args, send):
    if args.wav:
        with wave.open(args.wav, "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("Expected a mono 16 kHz, 16-bit PCM WAV")
            loop = asyncio.get_running_loop()
            start = loop.time()
            while chunk := audio.readframes(1600):
                send(chunk)
                await asyncio.sleep(max(0, start + audio.tell() / 16000 - loop.time()))
        return

    try:
        import sounddevice as sd
    except ImportError:
        raise SystemExit("Install microphone support with python -m pip install sounddevice") from None

    with sd.RawInputStream(device=args.device, samplerate=16000, channels=1, dtype="int16") as mic:
        print(f"Microphone ON for {args.seconds} seconds. Speak now.", flush=True)
        for _ in range(args.seconds * 10):
            data, overflow = await asyncio.to_thread(mic.read, 1600)
            if overflow:
                print("Warning: microphone input overflow")
            send(bytes(data))


async def display(outputs):
    while True:
        packet = await outputs.get()
        data = packet["data"]
        meta = packet.get("meta_info", {})
        if data == "transcriber_connection_closed":
            if meta.get("connection_error"):
                raise ConnectionError(meta["connection_error"])
            print("Session closed")
            return
        if data == "speech_started":
            print("Speech detected")
        elif isinstance(data, dict):
            if data["type"] == "transcript":
                language = meta.get("transcriber_detected_language")
                label = f" [{language}]" if language else ""
                print(f"FINAL{label} {data['content']}", flush=True)
            elif data["type"] == "interim_transcript_received":
                print(f"Partial: {data['content']}", flush=True)


async def run(args):
    language = "en" if args.mode == "pro" else args.mode
    model = MULTILINGUAL if language in ("auto", "ko") else f"zoom-scribe-{language}"
    if args.mode == "pro":
        model = "zoom-scribe-en-pro"
    print(f"Sending audio to Zoom Scribe Live ({model})")
    key = os.getenv("ZOOM_AI_API_KEY") or getpass("Zoom AI API key: ").strip()
    if not key:
        raise ValueError("A Zoom AI API key is required")

    inputs, outputs = asyncio.Queue(), asyncio.Queue()
    transcriber = ZoomScribeTranscriber(
        "default", model=model, language=language, transcriber_key=key, input_queue=inputs, output_queue=outputs
    )

    def send(chunk):
        inputs.put_nowait({"data": chunk, "meta_info": {"io": "default"}})

    worker = asyncio.create_task(transcriber.transcribe())
    reader = asyncio.create_task(display(outputs))
    source = asyncio.create_task(capture(args, send))
    try:
        await asyncio.wait([source, worker], return_when=asyncio.FIRST_COMPLETED)
        if source.done():
            await source
        else:
            source.cancel()
        await inputs.put({"meta_info": {"eos": True}})
        await asyncio.wait_for(worker, timeout=30)
        await reader
        if not transcriber.session_closed.is_set():
            raise ConnectionError("Zoom did not confirm session closure")
    finally:
        for task in (source, worker, reader):
            task.cancel()
        await asyncio.gather(source, worker, reader, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(run(parse_args()))
    except (OSError, ValueError, wave.Error, asyncio.TimeoutError) as exc:
        raise SystemExit(str(exc) or type(exc).__name__) from None
