"""Archive-only analysis. Nothing here can enter the selector."""
from .common import *
from baseline.stpq.p6_build_profile.common import DIMS
def main():
    rows=[];sl=[];stats=[]
    qps={(x['dataset'],x['top_c'],x['R']):x['qps'] for x in table(P6/'QUERY_SUMMARY.csv') if x['version']=='V5G'}
    for ds in DATASETS:
        i=locked(ds+'/BASE')
        with np.load(i['pca']) as z:e=z['eigenvalues'].astype(float)
        e=e.flatten()
        assert (np.diff(e)<1e-8).all()
        def meta(s):
            h,m,t=s;eff=e.sum()**2/(e@e)
            return dict(dataset=ds,partition=i['partition_sha256'],pca=i['pca_sha256'],batch=i['batch'],h=h,m=m,t=t,E1=e[:h].sum()/e.sum(),E2=(e[:h]@e[:h])/(e@e),delta32=e[h-32:h].sum()/e.sum(),eff=eff,eff_norm=eff/len(e))
        for x in table(P5/ds/'CURVE_RESULTS.csv'):
            if not x.get('config_id','').startswith('A_'):continue
            s=list(map(int,x['config_id'].split('_')[1:]))
            rows.append(dict(**meta(s),codec='G41',C=x['top_c'],R=x['R'],L=x['local_k'],mode=x.get('mode'),scan=x.get('mean_scanned'),route=x.get('route_coverage'),coverage=x['coverage'],rmse=x.get('neighbor_rmse'),recall=x['recall'],qps=x['qps'],transform=x.get('pstar_sha256'),source=x.get('source_file') or 'P5'))
        for x in table(P6/'QUALITY.csv'):
            if x['dataset']==ds and x['version']=='V5G':
                rows.append(dict(**meta(DIMS[ds]),codec='V5G',C=x['top_c'],R=x['R'],L=x['local_k'],coverage=x['coverage'],rmse=x['rmse'],recall=x['recall'],qps=qps.get((ds,x['top_c'],x['R'])),source='P6-3BC'))
        for r in i['R']:
            for tc in i['C']:
                found={}
                for x in rows:
                    if x['dataset']==ds and x['codec']=='G41' and int(x['C'])==tc and int(x['R'])==r and x['coverage']:
                        found[x['h']]=x
                for a,b in itertools.combinations(sorted(found),2):
                    j,k=found[a],found[b]
                    sl.append(dict(dataset=ds,C=tc,R=r,h0=a,h1=b,deltaE1=k['E1']-j['E1'],deltaE2=k['E2']-j['E2'],coverage_gain=float(k['coverage'])-float(j['coverage'])))
        for g in i['targets']:
            for s in sorted({(x['h'],x['m'],x['t']) for x in rows if x['dataset']==ds}):
                ok=[x for x in rows if x['dataset']==ds and x['codec']=='G41' and (x['h'],x['m'],x['t'])==s and float(x['recall'])>=g and x['qps']]
                w=max(ok,key=lambda x:float(x['qps'])) if ok else {}
                stats.append(dict(**meta(s),target=g,C=w.get('C'),R=w.get('R'),qps=w.get('qps'),recall=w.get('recall')))
    for f,obs in [('HISTORY',rows),('WIDTH_PAIRS',sl),('HISTORICAL_TARGETS',stats)]:csv_write(OUT/(f+'.csv'),obs)
    print(len(rows),len(sl))
if __name__=='__main__':main()
