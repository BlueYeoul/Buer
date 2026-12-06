import sys, numpy as np, torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor
mdir, d = sys.argv[1], sys.argv[2]
audio = np.fromfile(f"{d}/audio16.f32", dtype=np.float32)
fe = WhisperFeatureExtractor.from_pretrained(mdir)
mel = fe(audio, sampling_rate=16000, return_tensors="np").input_features[0]
mel.astype(np.float32).tofile(f"{d}/mel.f32")
model = WhisperForConditionalGeneration.from_pretrained(mdir, torch_dtype=torch.float32).eval()
proc = WhisperProcessor.from_pretrained(mdir)
with torch.no_grad():
    enc = model.model.encoder(torch.from_numpy(mel)[None]).last_hidden_state
    enc[0].numpy().astype(np.float32).tofile(f"{d}/enc.f32")
    tok = proc.tokenizer
    prompt = [tok.convert_tokens_to_ids(t) for t in ["<|startoftranscript|>", "<|"+sys.argv[3]+"|>", "<|transcribe|>", "<|notimestamps|>"]]
    open(f"{d}/prompt.txt","w").write(" ".join(map(str,prompt)))
    out = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([prompt]))
    out.logits[0,-1].numpy().astype(np.float32).tofile(f"{d}/logits.f32")
    gen = model.generate(torch.from_numpy(mel)[None], language=sys.argv[3], task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
    text = proc.batch_decode(gen, skip_special_tokens=True)[0]
open(f"{d}/ref_text.txt","w").write(text.strip())
print("ref:", text)
