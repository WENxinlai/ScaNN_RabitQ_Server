"""Recompute every reused historical point from preserved formal observations."""
import csv
import json
import math
from collections import defaultdict
import numpy as np
from .common import ROOT, OUT, file_sha, dump


def main():
    points=list(csv.DictReader((OUT/'POINTS.csv').open()))
    selected=defaultdict(list)
    for row in points:
        if row['source']=='archived':selected[row['source_job']].append(row)
    sources=[]; count=0
    for job,rows in selected.items():
        original=ROOT/'V100/e2e_dedup/runs'/job/'RAW.csv'
        snapshot=OUT/'archive'/f'{job}_RAW.csv'
        if not snapshot.exists():snapshot.write_bytes(original.read_bytes())
        assert file_sha(snapshot)==file_sha(original)
        groups=defaultdict(list)
        for r in csv.DictReader(snapshot.open()):groups[r['configuration']].append(r)
        for row in rows:
            raw=groups[row['configuration']]
            assert len(raw)==10 and sorted(r['direction'] for r in raw)==['forward']*5+['reverse']*5
            assert len({r['flags_sha256'] for r in raw})==1
            seconds=np.array([float(r['seconds']) for r in raw])
            assert np.isfinite(seconds).all() and (seconds>0).all()
            expected=dict(median_s=np.median(seconds),q1_s=np.quantile(seconds,.25),q3_s=np.quantile(seconds,.75),qps=int(row['batch'])/np.median(seconds))
            for key,value in expected.items():assert math.isclose(float(row[key]),value,rel_tol=1e-12),(job,row['configuration'],key)
            for key in ['duplicate_recall','precision','f1','agreement']:
                assert all(math.isclose(float(row[key]),float(r[key]),rel_tol=1e-12) for r in raw),(job,row['configuration'],key)
            assert all(int(r['fp'])==0 for r in raw)
            count+=1
        sources.append(dict(job=job,original=str(original.relative_to(ROOT)),snapshot=str(snapshot.relative_to(ROOT)),sha256=file_sha(original),reused_points=len(rows),original_raw_rows=sum(map(len,groups.values()))))
    result=dict(status='pass',archived_points_verified=count,formal_observations_verified=count*10,median_iqr_qps_and_quality_verified=True,sources=sources)
    dump(OUT/'ARCHIVE_AUDIT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='sources'}))
    return result


if __name__=='__main__':main()
