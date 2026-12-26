from .common import *
def freeze_choice():
    stages=[]
    for n in range(3):
        a=lock75(f'GATE_{n}')
        stages.append(a['gm'])
        if not a['advance']:break
    chosen=int(np.argmin(stages))
    info={};ref=lock75()['reference'];rows=[];total=0
    for d in DATASETS:
        inp=lock75(d+'/INPUT');b0=inp['meta']['cap_bytes']
        a=read(OUT/d/'CAL_0.json');z=read(OUT/d/f'CAL_{chosen}.json')
        picks={}
        for name in ('V0','V1','serial','V2'):
            series=[x for x in (z if name=='V2' else a) if x['method']==name and x['trial']]
            assert len(series)==5 and all(x['decision']==series[0]['decision'] for x in series)
            pick=series[0]['decision'];picks[name]=pick
            if name=='V2':
                picks['tier']=series[0]['tier']
                if pick['s'] and pick['s'] not in ref[d]:ref[d].append(pick['s'])
            rows.append(dict(dataset=d,method=name,s=pick['s'],tier=series[0]['tier'],bytes=pick.get('bytes'),cap=b0,status='SELECT' if pick['s'] else 'REJECT',**stats([x['seconds'] for x in series])))
        assert picks['V2']==picks['serial']==(picks['V1'] if picks['V1']['s'] else picks['V0'])
        assert picks['tier']==(1 if picks['V1']['s'] else 2 if picks['V0']['s'] else 0)
        for name,pct in [('V0',120),('V1',100)]:
            assert picks[name]==prev.lock75(d+'/DECISIONS')['choices'][str(pct)]['B']
        info[d]=picks
        total+=len(ref[d])*sum(tc*inp['L']>=r for tc in TCS for r in inp['R'])+13
    assert 2839<=total<=3106
    code={f.name:sha(f) for f in CODE.glob('*.py') if f.stem in ['common','selector','development','gate','rebuild','formal','gpu','prefix','seal','launch']}
    seal('IMPLEMENTATION',dict(stage=chosen,gm=stages,code=code))
    seal('SELECTOR_LOCK',dict(time=time.time(),stage=chosen,decisions=info,reference=ref,total=total,initial=sha(OUT/'EXPERIMENT_LOCK.json'),code=code))
    csv_write(OUT/'DECISIONS.csv',rows)
    print('Frozen',chosen,total)
if __name__=='__main__':freeze_choice()
