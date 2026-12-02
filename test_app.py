import os, unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app,tone,pcm_to_wav,wav_to_pcm,is_voice,quality,MAX_BYTES
class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'VOICE_MODE':'fixture'}); self.env.start(); self.addCleanup(self.env.stop)
        self.client=TestClient(app); self.addCleanup(self.client.close)
    def test_health(self):
        self.assertEqual(self.client.get('/health').json()['mode'],'fixture')
    def test_pcm(self):
        x=tone(500); self.assertEqual(wav_to_pcm(pcm_to_wav(x)),x)
        self.assertTrue(is_voice(x[:640])); self.assertFalse(is_voice(bytes(640)))
    def test_speech_pipeline_fixture(self):
        r=self.client.post('/transcribe',content=pcm_to_wav(tone(500)),headers={'Content-Type':'audio/wav'})
        self.assertEqual(r.status_code,200); self.assertEqual(r.json()['text'],'status'); self.assertIn('operational',r.json()['reply']); self.assertEqual(r.json()['frames'],25); self.assertEqual(r.json()['voiced_frames'],25)
    def test_tts_fixture(self):
        r=self.client.post('/synthesize',json={'text':'help'}); self.assertEqual(r.status_code,200); self.assertEqual(r.headers['X-Voice-Mode'],'fixture')
        stt=self.client.post('/transcribe',content=r.content,headers={'Content-Type':'audio/wav'}); self.assertEqual(stt.json()['text'],'help')
    def test_audio_validation(self):
        h={'Content-Type':'audio/wav'}
        self.assertEqual(self.client.post('/transcribe',content=b'junk',headers=h).status_code,422)
        self.assertEqual(self.client.post('/transcribe',content=pcm_to_wav(tone(500),8000),headers=h).status_code,422)
        self.assertEqual(self.client.post('/transcribe',content=bytes(MAX_BYTES+4097),headers=h).status_code,413)
        self.assertEqual(self.client.post('/transcribe',content=b'junk').status_code,415)
    def test_quality(self):
        self.assertEqual(quality('a b c','a x c')['wer'],1/3); self.assertEqual(quality('cat','car')['cer'],1/3)
        self.assertEqual(self.client.post('/evaluate',json={'reference':'  ','hypothesis':''}).status_code,422)
    def test_ws(self):
        with self.client.websocket_connect('/stream') as ws:
            self.assertEqual(ws.receive_json()['event'],'ready'); pcm=tone(500)
            for i in range(0,len(pcm),640):
                ws.send_bytes(pcm[i:i+640]); self.assertTrue(ws.receive_json()['voice'])
            ws.send_text('end'); self.assertEqual(ws.receive_json()['text'],'status')
    def test_ws_invalid_frame(self):
        with self.client.websocket_connect('/stream') as ws:
            ws.receive_json(); ws.send_bytes(b'x'); self.assertEqual(ws.receive_json()['event'],'error')
    def test_ws_silence(self):
        with self.client.websocket_connect('/stream') as ws:
            ws.receive_json(); ws.send_bytes(bytes(640)); self.assertFalse(ws.receive_json()['voice']); ws.send_text('end'); self.assertEqual(ws.receive_json()['text'],'')
if __name__=='__main__': unittest.main()
