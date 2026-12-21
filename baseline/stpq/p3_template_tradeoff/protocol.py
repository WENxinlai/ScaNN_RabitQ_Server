"""Predeclared grid; no test-driven configuration selection."""
from .common import *

CONFIGS=[]
for name,dims in [
 ('A600',[64,64,384]),('A700',[96,96,320]),('A750',[128,64,320]),
 ('A775',[128,96,288]),('A800-H128',[128,128,256]),('A800',[160,32,320]),
 ('A850',[160,96,256]),('A900',[192,64,256]),('A950',[224,32,256]),
 ('A1000',[224,96,192]),('A1050',[224,160,128]),('A1100',[256,128,128]),
 ('A1150',[256,192,64]),('A1175',[256,224,32]),('A1200',[256,256,0]),
 ('L800',[512,0,0]),('L750',[448,64,0]),('L700',[384,128,0]),('L600',[256,256,0]),
 ('D750',[480,0,32]),('D700',[416,64,32]),('D600',[288,192,32]),('B3',[128,128,256])]:
 bits=[16,8,4] if name.startswith('A') else [10,8,7] if name=='B3' else [8,4,0]
 c=cfg(bits,dims,name);a=2 if name=='B3' else 1
 c.update(active_segments=a,stage1_dim=sum(dims[:a]),family=name[0],
          average_bits=sum(b*d for b,d in zip(bits,dims))/512,
          degenerate=any(d==0 for d in dims),discarded_dim=sum(d for b,d in zip(bits,dims) if b==0))
 CONFIGS.append(c)
TARGETS=[.90,.95,.95814,.97,.98]
CAPS=[.75,.90,1.,1.2,1.5]

def grid():
 rows=[]
 for c in CONFIGS:
  for tc in TCS:
   for r in [128,256]:
    rows.append(dict(config_id=c['config_id'],top_c=tc,R=r,local_k=32,
                     legal=tc*32>=r,reason='' if tc*32>=r else 'top_c * local_k < R'))
 for name in ['cuVS individual','Full FP16']:
  rows.extend(dict(config_id=name,top_c=tc,R=None,local_k=None,legal=True,reason='') for tc in TCS)
 return rows

def main():
 assert not (OUT/'EXPERIMENT_LOCK.json').exists(), 'Never overwrite a run lock'
 OUT.mkdir(parents=True,exist_ok=True)
 old=read(ROOT/'V100/stpq/p2_allocation_execution/EXPERIMENT_LOCK.json')
 info=dict(start_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
  locked_at=time.time(),approval='User confirmed 601-point protocol and independent winner-union retest',
  dataset='LAION',inputs=old['inputs']['LAION'],configs=CONFIGS,grid=grid(),targets=TARGETS,memory_caps=CAPS,
  timing=dict(rounds=5,directions=['forward','reverse'],warmup=2,calls_per_group=3,
              boundary='GPU FP32 query to GPU original Top10 IDs',excluded=['build','JIT','transfer','GT'],
              exclusive_same_gpu=True,bootstrap=2000),
  representation=dict(PCA='Frozen uncentered residual second moment',seed=100,rho_count=41,
   rho_range=[.55,1.],scale='FP32 LS',head_operands='FP16',accumulation='FP32',
   beta='FP16 beta_head + FP16 beta_delta',stage2='Reuse FP16-operand head score + FP32 tail dot products; production mode 0',
   offline='Full reconstructed FP32 score + beta_head + beta_delta; numerical differences reported',
   discarded_dims='No code, no reranking recovery; historical query-independent beta formula retained'),
  winners='Union of fastest feasible points for 5 caps x 5 targets x {A,A+L/D,A+B3,all}, nondegenerate A, B3, cuVS; deduplicated before independent retest',
  decisions=dict(payload_gate=8,old_fp16_loss_pp=.20,old_rmse_ratio=1.,main_cap=1.,
   main_targets=[.95,.95814,.97],retention=.95,second_template_gain=1.05,speed_ci_lower=1.),
  additions='OpenAI/DEEP performance pending separate confirmation; Cohere/GIST history only')
 assert sum(r['legal'] for r in grid())==601
 dump(OUT/'START_STATE.json',dict(commit=info['start_commit'],
   status=subprocess.check_output(['git','status','--porcelain=v1','-uno'],text=True),
   staged=subprocess.check_output(['git','diff','--cached','--name-only'],text=True),protected=protected()))
 dump(OUT/'EXPERIMENT_LOCK.json',info)
 (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
 write_csv(OUT/'GRID.csv',grid())
 counts=[]
 for bits in [[16,8,4],[8,4,0],[10,8,7]]:
  for budget in sorted(set(c['average_bits'] for c in CONFIGS)):
   triples=[(a,b,512-a-b) for a in range(32,513,32) for b in range(0,513-a,32)]
   eq=[x for x in triples if sum(d*v for d,v in zip(x,bits))==budget*512]
   counts.append(dict(bits=bits,budget=budget,nonempty_exact=sum(all(d>0 for d in x) for x in eq),
                      including_degenerate_exact=len(eq),criterion='Exact payload budget; positive first segment; 32D alignment; no E1 filtering'))
 write_csv(OUT/'LEGAL_SPLIT_COUNTS.csv',counts)
 (OUT/'PROTOCOL.md').write_text('# P3 LAION frozen protocol\n\n'
  '用户已确认601个合法测速点和独立胜出点复测。23个STPQ形状全部保留，不按质量/码长提前过滤。\n\n'
  '生产B3直接复用；A扩展R=256与空尾段；L/D在SMEM在线解码最多512D，丢弃维度不参与精排。'
  '所有主CUDA路径使用历史mode=0，即FP16头部操作数评分加FP32尾段和FP16 beta_delta；离线完整FP32重构评分单列。'
  '不使用整库常驻展开头段，不使用原始底库精排。\n\n'
  '同卡按配置正反序交替5轮，每时段2预热+3次同步wall-clock，10组均值中位数/IQR。'
  'CPU索引换入发生在计时与预热之前；每次计时拥有完整GPU常驻索引。'
  '曲线胜出点锁定后另做独立复测，配对bootstrap2000次。\n\n'
  '实际完整常驻字节用于预算筛选，查询临时峰值另报；A1200单列退化两段。'
  '95%保留率跨界为证据不足；质量失败不等于执行失败。图只连接实测Pareto点，无插值。\n\n'
  '补充OpenAI/DEEP网格另行确认，本锁不授权其正式测速。\n\n'
  '完整机器可读协议：EXPERIMENT_LOCK.json；对应SHA-256见同名sha256文件。\n')
 dump(OUT/'STATUS.json',dict(state='PREPARING',formal_started=False,lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json')))

if __name__=='__main__':main()
