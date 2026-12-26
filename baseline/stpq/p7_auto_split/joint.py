from .model import *
def run(ds):
    dev=check();dest=OUT/ds
    hw=locked('DEVICE_MODEL')
    old.extension();api.extension('fp16')
    c=base(ds)
    path=dest/'JOINT.json';trials=read(path) if path.exists() else []
    for trial in range(6):
        for cap in ([100,120] if trial%2==0 else [120,100]):
            if any(z['budget']==cap and z['trial']==trial for z in trials):continue
            check();torch.cuda.reset_peak_memory_stats()
            z,act,rows,gt=select(c,cap,hw)
            z.update(trial=trial,uuid=dev)
            print(ds,cap,trial,z['seconds'],z['joint']['s'],flush=True)
            if not trial:
                csv_write(dest/f'REPLAY_{cap}.csv',act)
                measurements={}
                for x in rows:measurements[x['s'][0],x['C'],x['R']]={k:x[k] for k in ['C','R','U','A','S','scans','reuse']}
                csv_write(dest/f'LAYERS_{cap}.csv',[dict(h=k[0],**x) for k,x in measurements.items()])
                csv_write(CACHE/ds/f'predictions_{cap}.csv',rows)
            trials.append(z);dump(path,trials)
    for cap in [100,120]:
        sub=[z for z in trials if z['budget']==cap]
        assert all(z['joint']==sub[0]['joint'] for z in sub)
    dump(dest/'joint.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
