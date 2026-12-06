import sys, json, numpy as np
sys.path.insert(0,'')
from supertonic import TTS
out=sys.argv[1]
tts=TTS(model_dir="/Volumes/Osaka/Buer/models/supertonic-3", auto_download=False)
style=tts.get_voice_style(voice_name="M1")
captured=[]
orig=np.random.randn
def fake(*shape):
    v=np.random.default_rng(42).standard_normal(shape).astype(np.float32); captured.append(v); return v
np.random.randn=fake
text="Buer is ready. The spreadsheet has been updated with three new rows."
wav,dur=tts.synthesize(text, voice_style=style, lang="en", total_steps=5, speed=1.05)
np.random.randn=orig
captured[0].tofile(f"{out}/e2e_noise.bin"); wav.astype(np.float32).tofile(f"{out}/e2e_wav.bin")
json.dump({"text":text,"lang":"en","voice":"M1","steps":5,"speed":1.05,"noise_len":int(captured[0].size),"wav_len":int(wav.size),"dur":float(dur[0]) if hasattr(dur,'__len__') else float(dur)},open(f"{out}/e2e.json","w"))
print(wav.shape, dur, captured[0].shape)
