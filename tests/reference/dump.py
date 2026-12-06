import json, sys, numpy as np, onnxruntime as ort
sys.path.insert(0, "")
from supertonic.core import UnicodeProcessor
M="/Volumes/Osaka/Buer/models/supertonic-3"
out=sys.argv[1]
proc=UnicodeProcessor(f"{M}/onnx/unicode_indexer.json")
ids,mask=proc(["안녕하세요, 저는 부에르입니다. 오늘 회의는 세 시에 시작합니다."],"ko")
st=json.load(open(f"{M}/voice_styles/F1.json"))
ttl=np.array(st["style_ttl"]["data"],dtype=np.float32).reshape(st["style_ttl"]["dims"])
dp=np.array(st["style_dp"]["data"],dtype=np.float32).reshape(st["style_dp"]["dims"])
man=[]
def save(tag, model, feeds):
    s=ort.InferenceSession(f"{M}/onnx/{model}.onnx", providers=["CPUExecutionProvider"])
    outs=s.run(None, feeds)
    ent={"model":f"{M}/onnx/{model}.onnx","tag":tag,"inputs":[],"outputs":[]}
    for k,v in feeds.items():
        f=f"{out}/{tag}_in_{k}.bin"; v.tofile(f); ent["inputs"].append({"name":k,"dtype":str(v.dtype),"shape":list(v.shape),"file":f})
    for o,v in zip(s.get_outputs(),outs):
        f=f"{out}/{tag}_out_{o.name}.bin"; v.astype(v.dtype).tofile(f); ent["outputs"].append({"name":o.name,"dtype":str(v.dtype),"shape":list(v.shape),"file":f})
    man.append(ent); return outs
dur,=save("dp","duration_predictor",{"text_ids":ids,"style_dp":dp,"text_mask":mask})
emb,=save("te","text_encoder",{"text_ids":ids,"style_ttl":ttl,"text_mask":mask})
sr=44100; chunk=512*6
L=int((dur.max()*sr+chunk-1)/chunk)
rng=np.random.default_rng(0)
xt=rng.standard_normal((1,144,L)).astype(np.float32)
wl=(dur*sr).astype(np.int64); ll=(wl+chunk-1)//chunk
lmask=(np.arange(L)<ll[:,None]).astype(np.float32).reshape(1,1,L)
xt=xt*lmask
x1,=save("ve","vector_estimator",{"noisy_latent":xt,"text_emb":emb,"style_ttl":ttl,"latent_mask":lmask,"text_mask":mask,"current_step":np.array([0],np.float32),"total_step":np.array([5],np.float32)})
save("vo","vocoder",{"latent":x1})
json.dump(man,open(f"{out}/manifest.json","w"),indent=1)
print("dur",dur,"L",L,"ids",ids.shape)
