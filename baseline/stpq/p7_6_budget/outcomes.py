from .common import *
def number(r,k):
    return float(r[k]) if r.get(k) else None
def outcome():
    mt=table(OUT/'MAIN.csv')
    bt=table(OUT/'BUILD_TRIALS.csv')
    bs={z['dataset']:z for z in table(OUT/'BUILD_SUMMARY.csv')}
    fs=table(OUT/'FRESH_TARGETS.csv')
    controls=table(OUT/'TARGETS.csv')
    alloc=lock75('SELECTOR_LOCK')['decisions']
    checks=[];trials=[];costs=[];sweeps=[]
    for d in DATASETS:
        frozen=[z for z in mt if z['dataset']==d]
        r=[z for z in fs if z['method']=='V2' and z['dataset']==d]
        assert len(r)==len(frozen)*5
        passed=lambda z:z['passed']=='True'
        fast=lambda z:passed(z) and (number(z,'retention') or 0)>=.90
        fr=0;level=0;drift=0
        for x in bt:
            if x['dataset']!=d:continue
            j=x['trial'];v=[z for z in r if z['trial']==j]
            a=all(map(passed,v))
            fields=dict(dataset=d,trial=j,s=x['s'],tier=x['tier'],bytes=x['resident'],paired_ratio=x['ratio'],
                        changed=v[0]['changed'],tier2_s=x.get('tier2_s'),recall_pass=a,
                        targets=len(v),reached=sum(map(passed,v)),qps90=sum(map(fast,v)),
                        worst_ret=min(number(z,'retention') or 0 for z in v) if all(z.get('retention') for z in v) else None)
            fr+=int(a);level+=int(x['tier']=='1');drift+=int(v[0]['changed']=='True')
            trials.append(fields)
            for path in (OUT/d/('fresh_'+j)).glob('*.json'):
                a=read(path)
                sweeps.append(dict(dataset=d,trial=j,shape=path.stem,seconds=a['timing_s'],points=len(a['points'])))
        decision=alloc[d];pick=decision['V2']
        high=int(frozen[0]['cap_bytes'])
        met=sum(x['status']=='PASS' for x in frozen)
        rb=[number(x,'ret_ratio') for x in frozen]
        b=bs[d]
        checks.append(dict(dataset=d,n=len(frozen),tier=decision['tier'],s=pick['s'],bits=pick.get('bits'),
           freeze_recall=sum(float(x['recall'] or 0)>=float(x['target']) for x in frozen),freeze90=met,
           freeze95=sum((v or 0)>=.95 for v in rb),min_ret=min(rb) if all(rb) else None,
           memory0=bool(pick['s'] and pick['bytes']<=high),memory_max=bool(pick['s'] and pick['bytes']<=high*6//5),
           mib=pick['bytes']/2**20 if pick['s'] else None,native_mib=high/2**20,rel=pick['bytes']/high if pick['s'] else None,
           n_fresh=len(r),fresh_recall=sum(map(passed,r)),fresh90=sum(map(fast,r)),build_ok=fr,tier1=level,drift=drift,
           paired_build=float(b['ratio_median']),stable_lead=float(b['ratio_high'])<1,build110=b['pass_1.1']=='True',
           build100=b['pass_1.0']=='True',stable_query_gain=sum((number(x,'speed_lo') or 0)>1 for x in frozen)))
    checks.sort(key=lambda x:x['bits'] or float('inf'))
    summary=[]
    def accept(name,total,n,minimum,challenge):
        summary.append(dict(item=name,actual=total,denominator=n,minimum=minimum,challenge=challenge,basic='PASS' if total>=minimum else 'FAIL',stretch='PASS' if total>=challenge else 'FAIL'))
    def count(k):return sum(x[k] for x in checks)
    accept('frozen absolute',count('freeze_recall'),15,15,15)
    accept('frozen >=90%',count('freeze90'),15,15,15)
    accept('frozen >=95%',count('freeze95'),15,15,15)
    for x in summary:
        if x['item'] in ('frozen >=95%','build <=1.00'):
            x.update(minimum='—',basic='N/A')
        if x['item'] in ('frozen >=90%','build <=1.10'):
            x.update(challenge='—',stretch='N/A')
    groups={k:[x for x in checks if group(x['dataset'])==k] for k in sorted(set(group(d) for d in DATASETS))}
    eq=sum(all(z['memory0'] and z['n']==z['freeze90'] for z in g) for g in groups.values())
    accept('equal bytes and >=90%',eq,5,4,5)
    accept('Bmax',count('memory_max'),7,7,7)
    accept('rebuild absolute',count('fresh_recall'),75,72,75)
    accept('rebuild >=90%',count('fresh90'),75,72,75)
    accept('complete builds',count('build_ok'),35,34,35)
    accept('build <=1.10',count('build110'),7,7,7)
    accept('build <=1.00',count('build100'),7,7,7)
    weighted=[]
    for key,g in groups.items():
        weighted.append(dict(dataset=key,all_pass=all(z['freeze90']==z['n'] for z in g),
            all_equal=all(z['memory0'] for z in g),fresh_ratio=sum(z['fresh_recall'] for z in g)/sum(z['n_fresh'] for z in g),
            fresh90_ratio=sum(z['fresh90'] for z in g)/sum(z['n_fresh'] for z in g),
            whole=np.mean([z['build_ok']/5 for z in g]),all_build110=all(z['build110'] for z in g)))
    for k,v in [('ACCEPTANCE',summary),('BY_SPLIT',checks),('STABILITY',trials),('EQUAL_WEIGHT',weighted),('SWEEP_COST',sweeps)]:csv_write(OUT/(k+'.csv'),v)
if __name__=='__main__':outcome()
