"""Voice support prototype: offline, bounded and stateless."""
from __future__ import annotations
import array, io, json, math, os, shutil, subprocess, sys, time, wave
from functools import lru_cache
from typing import Protocol
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field
RATE = 16000
MAX_SECONDS = 30
MAX_BYTES = RATE*2*MAX_SECONDS
MAX_WAV_BYTES = MAX_BYTES+4096
VAD_THRESHOLD = 350.0
app = FastAPI(title="Synthetic Voice Support Assistant", version="0.1.0")
def samples(pcm):
    if len(pcm)%2: raise ValueError("PCM16 requires an even byte count")
    buf=array.array('h'); buf.frombytes(pcm)
    if sys.byteorder!='little': buf.byteswap()
    return buf
def is_voice(pcm):
    x=samples(pcm)
    return bool(x) and math.sqrt(sum(v*v for v in x)/len(x))>=VAD_THRESHOLD
def pcm_to_wav(pcm,rate=RATE):
    b=io.BytesIO()
    with wave.open(b,'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(pcm)
    return b.getvalue()
def wav_to_pcm(data):
    if len(data)>MAX_WAV_BYTES: raise ValueError('Audio exceeds 30 seconds')
    try:
        with wave.open(io.BytesIO(data),'rb') as f:
            if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,RATE,'NONE'):
                raise ValueError('Expected mono uncompressed 16-bit PCM WAV at 16 kHz')
            if f.getnframes()>RATE*MAX_SECONDS: raise ValueError('Audio exceeds 30 seconds')
            pcm=f.readframes(f.getnframes())
            if len(pcm)!=f.getnframes()*2: raise ValueError('Truncated WAV')
            samples(pcm); return pcm
    except (wave.Error,EOFError) as exc: raise ValueError('Malformed WAV') from exc
def tone(frequency,duration=0.5,amplitude=5000):
    """Synthetic fixture, NOT speech."""
    a=array.array('h',(int(amplitude*math.sin(2*math.pi*frequency*i/RATE)) for i in range(int(duration*RATE))))
    if sys.byteorder!='little': a.byteswap()
    return a.tobytes()
class Recognizer(Protocol):
    def feed(self,pcm:bytes)->str: ...
    def finish(self)->str: ...
class ToneFixture:
    def __init__(self): self.pcm=bytearray()
    def feed(self,pcm): self.pcm.extend(pcm); return ''
    def finish(self):
        x=samples(bytes(self.pcm))
        if not is_voice(bytes(self.pcm)) or len(x)<RATE//10: return ''
        crossings=sum((a<0)!=(b<0) for a,b in zip(x,x[1:]))
        freq=crossings*RATE/(2*len(x))
        return 'status' if abs(freq-500)<45 else 'help' if abs(freq-1000)<45 else ''
@lru_cache(maxsize=1)
def vosk_model(path):
    from vosk import Model
    return Model(path)
class VoskRecognizer:
    def __init__(self):
        from vosk import KaldiRecognizer
        path=os.environ.get('VOSK_MODEL_PATH')
        if not path: raise RuntimeError('VOSK_MODEL_PATH is not set')
        self.rec=KaldiRecognizer(vosk_model(path),RATE); self.segments=[]
    def feed(self,pcm):
        if self.rec.AcceptWaveform(pcm):
            txt=json.loads(self.rec.Result()).get('text','')
            if txt: self.segments.append(txt)
            return ' '.join(self.segments)
        partial=json.loads(self.rec.PartialResult()).get('partial','')
        return ' '.join([*self.segments,partial]).strip()
    def finish(self):
        tail=json.loads(self.rec.FinalResult()).get('text','')
        return ' '.join([*self.segments,tail]).strip()
def provider_mode(): return os.getenv('VOICE_MODE','fixture')
def make_recognizer():
    if provider_mode()=='fixture': return ToneFixture()
    if provider_mode()=='offline': return VoskRecognizer()
    raise RuntimeError('VOICE_MODE must be fixture or offline')
def synthesize(text):
    if provider_mode()=='fixture': return pcm_to_wav(tone(500 if text.lower().strip()=='status' else 1000))
    if provider_mode()!='offline': raise RuntimeError('Unknown provider')
    binary=shutil.which('espeak-ng') or shutil.which('espeak')
    if not binary: raise RuntimeError('Install eSpeak NG for the offline provider')
    result=subprocess.run([binary,'--stdout','-v','en-us','--stdin'],input=text.encode('utf-8'),capture_output=True,timeout=10,check=True)
    if not result.stdout.startswith(b'RIFF'): raise RuntimeError('TTS did not produce a WAV')
    return result.stdout
def respond(text):
    t=text.lower()
    if 'status' in t: return 'Demo service status is operational.'
    if 'help' in t: return 'This is a demo. Ask for status or help.'
    return 'I could not determine the request. Try status or help.'
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1): nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]
def quality(reference,hypothesis):
    ref=reference.casefold().split(); hyp=hypothesis.casefold().split()
    if not ref: raise ValueError('Reference must contain at least one token')
    rc,hc=' '.join(ref),' '.join(hyp)
    return {'wer':distance(ref,hyp)/len(ref),'cer':distance(list(rc),list(hc))/len(rc)}
class SynthRequest(BaseModel):
    text:str=Field(min_length=1,max_length=500)
class EvalRequest(BaseModel):
    reference:str=Field(min_length=1,max_length=500)
    hypothesis:str=Field(max_length=500)
@app.get('/health')
def health(): return {'status':'ok','mode':provider_mode(),'audio_retention':False,'fixture_is_speech':False}
@app.post('/synthesize')
def tts(req:SynthRequest):
    try: return Response(synthesize(req.text),media_type='audio/wav',headers={'X-Voice-Mode':provider_mode()})
    except (RuntimeError,ImportError,subprocess.SubprocessError) as exc: raise HTTPException(503,'TTS provider unavailable') from exc
@app.post('/evaluate')
def evaluate(req:EvalRequest):
    try: return quality(req.reference,req.hypothesis)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
async def bounded_body(request):
    out=bytearray()
    async for chunk in request.stream():
        if len(out)+len(chunk)>MAX_WAV_BYTES: raise HTTPException(413,'Audio exceeds 30 seconds')
        out.extend(chunk)
    return bytes(out)
def transcribe(pcm):
    recognition=make_recognizer(); start=time.perf_counter()
    frames=[pcm[i:i+640] for i in range(0,len(pcm),640)]; voiced=0
    for frame in frames:
        voiced+=is_voice(frame); recognition.feed(frame)
    text=recognition.finish()
    return {'mode':provider_mode(),'text':text,'reply':respond(text),'frames':len(frames),'voiced_frames':voiced,'duration_ms':round(len(pcm)*1000/(2*RATE),1),'processing_ms':round((time.perf_counter()-start)*1000,2)}
@app.post('/transcribe')
async def stt(request:Request):
    if request.headers.get('content-type','').split(';')[0] not in ('audio/wav','audio/x-wav'): raise HTTPException(415,'Send raw audio/wav')
    try:
        pcm=wav_to_pcm(await bounded_body(request))
        from starlette.concurrency import run_in_threadpool
        return await run_in_threadpool(transcribe,pcm)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    except (RuntimeError,ImportError,OSError) as exc: raise HTTPException(503,'STT provider unavailable') from exc
@app.websocket('/stream')
async def stream(ws:WebSocket):
    await ws.accept()
    from starlette.concurrency import run_in_threadpool
    try:
        rec=await run_in_threadpool(make_recognizer); total,voiced,frame_count=0,0,0; start=time.perf_counter()
        await ws.send_json({'event':'ready','mode':provider_mode(),'sample_rate':RATE,'frame_bytes':640})
        while True:
            msg=await ws.receive()
            if msg['type']=='websocket.disconnect': return
            if msg.get('text')=='end':
                text=await run_in_threadpool(rec.finish)
                await ws.send_json({'event':'final','text':text,'reply':respond(text),'frames':frame_count,'voiced_frames':voiced,'processing_ms':round((time.perf_counter()-start)*1000,2)})
                break
            pcm=msg.get('bytes')
            if pcm is None or len(pcm)!=640:
                await ws.send_json({'event':'error','detail':"Use one 20ms PCM16 frame of 640 bytes or text 'end'"}); await ws.close(code=1003); return
            total+=len(pcm)
            if total>MAX_BYTES:
                await ws.send_json({'event':'error','detail':'Audio exceeds 30 seconds'}); await ws.close(code=1009); return
            v=is_voice(pcm); voiced+=v; frame_count+=1
            partial=await run_in_threadpool(rec.feed,pcm)
            await ws.send_json({'event':'frame','voice':v,'partial':partial})
    except WebSocketDisconnect: return
    except (RuntimeError,ImportError,OSError):
        await ws.send_json({'event':'error','detail':'STT provider unavailable'}); await ws.close(code=1011); return
    await ws.close()
