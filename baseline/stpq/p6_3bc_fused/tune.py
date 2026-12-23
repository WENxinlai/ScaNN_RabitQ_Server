from .common import *
a=read(OUT/'PILOT.json')
assert not any(any(r.get('diffs',[])) for r in a)
t={}
for v in a:
    if v.get('ms') and v['same_single']:
        key=str(v['width'])+'_'+str(v['bits'])
        t[key]=min(t.get(key,(1e8,1)),(np.median(v['ms']),v['warps']))
seal('WIDTH_LOCK',dict(widths={k:v[1] for k,v in t.items()},binary=sha(CACHE/'encoder.so'),pilot=sha(OUT/'PILOT.json'),time=time.time(),
        source={f.name:sha(f) for f in CODE.iterdir() if f.is_file()},fix='RMS uses FP32 reciprocal multiplication per ATen MeanOps after pilot division mismatch. No CF change. Compile-time policy specialization.'))
print(t)
