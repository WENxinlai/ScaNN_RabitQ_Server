"""Separately approved OpenAI/DEEP grids, isolated from the LAION lock."""
from .common import *
import sys

def main():
 ds=sys.argv[1];assert ds in ('OPENAI','DEEP');assert not (OUT/'EXPERIMENT_LOCK.json').exists()
 if ds=='OPENAI':
  specs=[('A600',[16,8,4],[128,384,1024]),('A700',[16,8,4],[192,576,768]),
   ('A7333',[16,8,4],[256,512,768]),('A800',[16,8,4],[256,768,512]),
   ('A850',[16,8,4],[256,960,320]),('A900',[16,8,4],[256,1152,128]),
   ('B7333',[10,8,7],[128,128,1280]),('B7458',[10,8,7],[224,32,1280])]
  tcs=TCS;rs=[32,64,128];d=1536;expected=338
 else:
  specs=[('A9333',[16,8,4],[32,32,32]),('B8333',[10,8,7],[32,32,32])]
  tcs=[32,64,96,128];rs=[64,128];d=96;expected=24
 configs=[]
 for name,bits,dims in specs:
  c=cfg(bits,dims,name);c.update(family=name[0],average_bits=sum(b*w for b,w in zip(bits,dims))/d,degenerate=False,discarded_dim=0);configs.append(c)
 rows=[dict(config_id=c['config_id'],top_c=tc,R=r,local_k=BUDGET[ds][2]) for c in configs for tc in tcs for r in rs]
 rows += [dict(config_id=name,top_c=tc,R=0,local_k=None) for name in ['cuVS individual','Full FP16'] for tc in tcs]
 assert len(rows)==expected
 info=dict(dataset=ds,locked_at=time.time(),approval='User separately confirmed supplementary grid; added OpenAI equal-payload equal-width A7333',
  configs=configs,grid=rows,top_c=tcs,R=rs,budget=BUDGET[ds],points=expected,
  inputs=read(ROOT/'V100/stpq/p2_allocation_execution/EXPERIMENT_LOCK.json')['inputs'][ds],
  timing='Same-dataset exclusive V100; 5 forward/reverse rounds; 2 warmups + 3 sync calls; median/IQR of ten means',
  representation='Frozen P2 PCA; 41-rho FP32 LS; FP16 beta_head/delta; mode0; no FP32 base rerank',
  quality='Original <=8-bit gate remains; separately report relaxed-payload tradeoff',
  source='Historical non-native partition for OpenAI/DEEP; no claim of matching LAION native cuVS partition origin')
 dump(OUT/'EXPERIMENT_LOCK.json',info);(OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
 write_csv(OUT/'GRID.csv',rows)
 (OUT/'PROTOCOL.md').write_text('# Supplementary '+ds+' protocol\n\n'+json.dumps(info,indent=2)+'\n')

if __name__=='__main__':main()
