from .verify import validate
from .bench import *
def trigger(ds):
    root=OUT/ds
    win=locked('WINNER')['winner']
    records=read(root/'FORMAL.json')
    def med(v):
        return float(np.median([x['seconds'] for x in records if x['version']==v and x['window']=='A' and x['trial']>=0]))
    rows=next(z['stages'] for z in read(root/'PROFILE_A.json') if z['version']==win)
    top=max(rows,key=lambda x:x['gpu_event_s'])
    return dict(ds=ds,cf=med(win),native=med(NATIVE),stage=top['stage'],trigger=med(win)>.8 and med(win)>med(NATIVE) and top['stage']=='fused_far')
def main(ds):
    test=trigger(ds)
    dump(OUT/ds/'OPTIONAL.json',test)
    print(test)
    if test['trigger']:
        validate(ds,True)
        vs=[locked('WINNER')['winner'],NATIVE]+EXTRA
        inp=inputs(ds)
        bench(inp,'RMS_TIMES',dict(A=vs,B=vs,C=vs))
        profile(inp,vs,'A','RMS_PROFILE')
if __name__=='__main__':execute('optional',main)
