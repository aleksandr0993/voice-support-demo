# Synthetic Voice Support Assistant

AI-assisted educational portfolio prototype for synthetic audio only. No customer audio, names or recordings. Audio is processed in memory. Not a production deployment or evidence of independent proficiency.

**Pipeline:** PCM WAV → 20 ms frame energy detector (simple VAD) → STT adapter → deterministic support intent response → TTS endpoint. WebSocket supports per-frame VAD, partial transcripts (offline adapter) and final transcripts. WER/CER evaluate normalized edit distances. Processing timings are not a production SLA.

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs.

Default VOICE_MODE=fixture maps a synthetic 500 Hz tone to "status" and 1000 Hz to "help". This **is not speech recognition or speech synthesis**.

```sh
curl -fsS -X POST http://127.0.0.1:8000/synthesize -H 'Content-Type: application/json' -d '{"text":"status"}' > synthetic.wav
curl -fsS -X POST http://127.0.0.1:8000/transcribe -H 'Content-Type: audio/wav' --data-binary @synthetic.wav
curl -fsS -X POST http://127.0.0.1:8000/evaluate -H 'Content-Type: application/json' -d '{"reference":"status","hypothesis":"status"}'
```

Optional offline speech: install Vosk (requirements-offline.txt), a compatible English Vosk model and eSpeak NG. Set VOICE_MODE=offline and VOSK_MODEL_PATH to your local model folder. Use synthetic speech only; if needed resample it locally to 16 kHz mono PCM16 WAV. Offline provider integration is implemented but not validated on real speech. No API keys required.

### API
- GET /health
- POST /transcribe: audio/wav, mono PCM16 16kHz, 30s limit
- POST /synthesize: text ≤500 characters; WAV response
- POST /evaluate: reference and hypothesis
- WS /stream: exact 640-byte binary frames; ready/frame/final/error events; text 'end' finishes

## Limitations and roadmap
Nine automated fixture tests cover REST/WS, validation, PCM, VAD, WER and CER. No speech quality claim or production readiness. No LLM, SIP/PBX, diarization, main speaker identification, robust VAD, auth, idle timeout or concurrency budgets. Use localhost only. Extend and independently defend the project before claiming any new competencies.
