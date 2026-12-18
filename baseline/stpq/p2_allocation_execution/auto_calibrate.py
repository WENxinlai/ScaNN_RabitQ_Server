"""Apply frozen A4 rule to each new spherical partition, base data only."""
import os,time
from . import common as C

def setup(ds):
 parent=C.OUT;part=C.CACHE/'partition'/ds/'spherical/partition_pca.npz';sub=parent/'p2_3/automatic'/ds
 sub.mkdir(parents=True,exist_ok=True);o=C.lock();o=dict(o,parent_lock_sha256=C.sha(parent/'EXPERIMENT_LOCK.json'),scope='Spherical-partition A4-Hybrid secondary validation, default seed100 only',partition_path=str(part),partition_sha256=C.sha(part))
 if not (sub/'EXPERIMENT_LOCK.json').exists():
  C.dump(sub/'EXPERIMENT_LOCK.json',o);(sub/'EXPERIMENT_LOCK.sha256').write_text(C.sha(sub/'EXPERIMENT_LOCK.json')+'\n')
 os.environ['STPQ_P2_PARTITION_OVERRIDE']=str(part);os.environ['STPQ_P2_MAIN_SEED_ONLY']='1';C.OUT=sub
 return parent,part,sub

def run(ds):
 parent,part,sub=setup(ds);z=C.np.load(part);counts=C.np.bincount(z['labels'].astype(int),minlength=len(z['centers']))
 if (counts==0).any():C.dump(sub/'UNSUPPORTED.json',dict(status='INFEASIBLE',reason='Same-partition native error reference unavailable for empty clusters; A4 RMSE acceptance cannot be evaluated'));return
 from .calibrate import run as calibrate
 calibrate(ds)
