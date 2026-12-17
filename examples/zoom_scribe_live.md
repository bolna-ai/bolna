# Test Zoom Scribe Live

Run these PowerShell commands from the repository root with Python 3.10.
This example sends microphone or WAV audio to Zoom and prints partial and final
transcripts. Use audio you have permission to send. No LLM, TTS or Redis is needed.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . sounddevice
.\.venv\Scripts\python.exe examples\zoom_scribe_live.py auto
```

Enter your Zoom AI Services key at the hidden prompt. If you already set
`ZOOM_AI_API_KEY`, the script uses it automatically. Keep the key out of source files.

When you see `Microphone ON`, say a sentence in English, pause for two seconds,
then speak Mandarin. Look for `FINAL [en]` and `FINAL [zh]`. After 30 seconds
the script stops recording and waits for the last results and session closure.
Single-language models may omit the language tag. The `ko` example uses
`zoom-scribe-ko`. In auto mode all ten languages are available. The default
silence between turns is 350 ms. Use the [agent configuration](../README.md#zoom-scribe-live)
to set language candidates, vocabulary or a different silence duration.

Try another mode or a shorter recording. English Pro requires model access.

```powershell
.\.venv\Scripts\python.exe examples\zoom_scribe_live.py zh --seconds 15
.\.venv\Scripts\python.exe examples\zoom_scribe_live.py en
.\.venv\Scripts\python.exe examples\zoom_scribe_live.py pro
```

Available modes are `auto`, `pro`, `zh`, `en`, `fr`, `it`, `pt`, `ja`, `ar`, `ko`, `de` and `es`.
Use `python -m sounddevice` in the virtual environment to list devices, then
add `--device 2` with the input index you want. Check Windows microphone permissions
for desktop apps if the microphone cannot open.

For real-time file playback, supply your own mono 16 kHz PCM16 WAV.
File mode does not require sounddevice and uses the full file.

```powershell
.\.venv\Scripts\python.exe examples\zoom_scribe_live.py auto --wav .\sample.wav
```

To run the offline provider tests without a Zoom key, install the dev dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest tests/test_zoom_scribe_transcriber.py -q
```
