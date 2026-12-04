"""Validate and summarize targeted offline results; never extrapolate speed."""
import csv,hashlib,json
from pathlib import Path
from decoupled_v2 import ROOT,OUT,dump,csv_write

JOBS={'SIFT':6,'T2I_OOD':72,'LAION_OOD':72,'LAION_ID':48,'GIST_ID':48,'DEEP_ID':48}
def read(job):
    f=OUT/job/'ALL_POINTS.csv'
    if not f.exists():return []
    rows=list(csv.DictReader(f.open()))
    for r in rows:
        for k,v in list(r.items()):
            if v in ('True','False'):r[k]=v=='True'
            elif v=='':r[k]=None
            elif k not in ('job','dataset','projection'):
                try:r[k]=float(v)
                except ValueError:pass
    return rows

def main():
    allrows=[];states={};checks=[]
    for job,n in JOBS.items():
        rows=read(job);allrows+=rows;f=OUT/job/'PROGRESS.json'
        states[job]=json.loads(f.read_text()).get('status') if f.exists() else 'pending'
        if states[job]!='complete':continue
        assert len(rows)==n,(job,len(rows))
        keys=[tuple(r[k] for k in ['projection','beta','D_head','top_c','R','tail_bits']) for r in rows]
        assert len(set(keys))==n
        for r in rows:
            assert 0<=r['stage1_recall_at10_R']<=1
            if r.get('final_recall') is not None:
                assert r['final_recall']<=r['stage1_recall_at10_R']+1e-12
                assert abs(r['delta_recall']-(r['baseline_recall']-r['final_recall']))<1e-12
            assert abs(r['dimension_speedup']-r['D']/r['D_head'])<1e-12
        m=json.loads((OUT/job/'MANIFEST.json').read_text())
        for fn,h in m['source_hashes'].items():assert hashlib.sha256((ROOT/'baseline/stpq'/fn).read_bytes()).hexdigest()==h,(job,fn)
        checks.append(job+': count, uniqueness, coverage bound, delta, dimension ratio, source hashes passed')
    historical=list(csv.DictReader((ROOT/'V100/stpq/decoupled_feasibility/ALL_POINTS.csv').open()))
    parity_count=0
    for r in allrows:
        if r['projection']!='residual_moment_v1':continue
        if not (r['job'].endswith('OOD') or (r['job']=='SIFT' and r['tail_bits']==4)):continue
        old=next(v for v in historical if v['dataset']==r['dataset'] and v['projection']=='residual' and int(v['D_head'])==r['D_head'] and int(v['top_c'])==r['top_c'] and int(v['R'])==128 and int(v['local_k'])==128)
        assert abs(float(old['stage1_recall_at10_R'])-r['stage1_recall_at10_R'])<1e-12
        assert abs(float(old['baseline_recall'])-r['baseline_recall'])<1e-12
        if r['job']=='SIFT':assert abs(float(old['final_recall'])-r['final_recall'])<1e-12
        parity_count+=1
    checks.append(f'{parity_count} historical v1 controls reproduced exactly')
    if all(v=='complete' for v in states.values()):
        assert json.loads((OUT/'CORRECTNESS.json').read_text())['status']=='passed'
        for job in ['GIST_ID','DEEP_ID','LAION_ID']:
            assert all(z['overlap']==1 for z in json.loads((OUT/job/'GT_AUDIT.json').read_text())['fp64_checks'])
        checks.append('scalar/CPU-GPU tests passed; 24 FP64 GT spot checks agree')
    launch=json.loads((OUT/'LAUNCH.json').read_text())
    unchanged=all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in launch['production_before'].items())
    assert unchanged
    csv_write(OUT/'ALL_POINTS.csv',allrows)
    lines=['# 解耦两阶段 v2 定向补测','','## 状态与口径','',str(states),'',
           '本轮全部为离线质量验证。D/D′是Stage1维度减少比；存储比为打包编码及必要元数据模型，均不是实测QPS或GPU峰值。delta为同一候选簇集合的原向量FP16基线Recall减去最终Recall，以下以百分点报告。',
           '', 'SIFT/T2I均10K测试query，LAION OOD为10K文本query，LAION ID为448独立图像query；GIST使用原数据1000条query，Deep使用10K query。各base1M；都扫描top_c32/48/64。GIST/Deep使用新建普通KMeans分区，其他复用既有分区，跨数据集差异包含分区影响。',
           '', '## A. SIFT：固定D′64、R128，只替换尾码精度','','|top_c|FP16基线|4-bit最终|8-bit最终|8-bit delta（百分点）|≤0.2pp|','|---:|---:|---:|---:|---:|---|']
    sift=read('SIFT')
    for tc in [32,48,64]:
        a=[r for r in sift if r['top_c']==tc and r['tail_bits']==4];b=[r for r in sift if r['top_c']==tc and r['tail_bits']==8]
        if a and b:
            a,b=a[0],b[0];lines.append(f"|{tc}|{a['baseline_recall']:.3%}|{a['final_recall']:.3%}|{b['final_recall']:.3%}|{b['delta_recall']*100:+.3f}|{'通过' if b['quality_pass_002'] else '未通过'}|")
    lines+=['','8-bit使用每32维FP16 scale及signed[-127,127]，4-bit使用[-7,7]。4-bit/top_c32应复现94.198%。同一粗排Top-R被两种尾码复用，故此差异直接对应精排表示。8-bit高于原向量FP16基线是当前不同浮点表示下的排序结果：旋转残差表示与直接对原向量取FP16并不逐位等价，不代表超过精确FP32。',
            '', '## B. 同模态：满足delta≤0.2pp的最快理论维度配置','','同一top_c内按最大D/D′、较小R、较高Recall选取。没有达标项则列该top_c最小delta；完整两种投影全部点在ALL_POINTS.csv。','','|数据集 / query数|top_c|投影|D′|R|D/D′|FP16基线|Stage1覆盖|最终Recall|delta(pp)|索引压缩比|≤0.2pp|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    idbest=[]
    for job in ['GIST_ID','DEEP_ID','LAION_ID']:
        rows=read(job)
        for tc in [32,48,64]:
            a=[r for r in rows if r['top_c']==tc]
            if not a:continue
            valid=[r for r in a if r['quality_pass_002'] and r['dimension_speedup']>=2]
            b=max(valid,key=lambda r:(r['dimension_speedup'],-r['R'],r['final_recall'])) if valid else min(a,key=lambda r:r['delta_recall'])
            idbest.append(b)
            lines.append(f"|{job} / {int(b['batch'])}|{tc}|{b['projection']}|{int(b['D_head'])}|{int(b['R'])}|{b['dimension_speedup']:.2f}|{b['baseline_recall']:.3%}|{b['stage1_recall_at10_R']:.3%}|{b['final_recall']:.3%}|{b['delta_recall']*100:+.3f}|{b['index_compression_ratio']:.2f}|{'通过' if b['quality_pass_002'] else '未通过'}|")
    csv_write(OUT/'ID_BEST.csv',idbest)
    lines+=['','LAION图像只有1,000,448行：前1M是base，末448是query，无行ID重叠。448条query时，1个GT命中对应0.02232个百分点；样本量较小。本轮未用跨模态文本query替代图像query。Deep为96维额外ID对照，不是高维数据；ANN-Benchmarks deep-image原库为9,990,000行，本轮取train前1M、沿用独立test。',
            '', '## C. OOD：Query-Aware 是否提高粗排覆盖','','以下固定最大D′（T2I80、LAION160）/R128，每个top_c报告本轮beta网格最佳；这是诊断性的测试集网格汇报，非独立验证集选定后盲测。提升相对v1纯底库残差二阶矩；另列中心化残差Cov以隔离中心化影响。','','|数据集|top_c|v1残差PCA|中心化残差Cov|最佳beta|Query-Aware覆盖|提升(pp)|','|---|---:|---:|---:|---:|---:|---:|']
    gains=[]
    for job in ['T2I_OOD','LAION_OOD']:
        rows=read(job)
        if not rows:continue
        for dh in sorted(set(r['D_head'] for r in rows)):
            for tc in [32,48,64]:
                a=[r for r in rows if r['D_head']==dh and r['top_c']==tc]
                old=next((r for r in a if r['projection']=='residual_moment_v1'),None)
                pure=next((r for r in a if r['projection']=='residual_cov'),None)
                qa=[r for r in a if r['projection']=='query_aware_cov']
                if not(old and pure and len(qa)==4):continue
                b=max(qa,key=lambda r:r['stage1_recall_at10_R'])
                gain=b['stage1_recall_at10_R']-old['stage1_recall_at10_R']
                gains.append(dict(job=job,D_head=dh,top_c=tc,beta=b['beta'],v1_coverage=old['stage1_recall_at10_R'],centered_residual_coverage=pure['stage1_recall_at10_R'],query_aware_coverage=b['stage1_recall_at10_R'],gain_pp=100*gain,gain_over_centered_pp=100*(b['stage1_recall_at10_R']-pure['stage1_recall_at10_R'])))
                if dh==max(r['D_head'] for r in rows):lines.append(f"|{job}|{tc}|{old['stage1_recall_at10_R']:.3%}|{pure['stage1_recall_at10_R']:.3%}|{b['beta']:.2f}|{b['stage1_recall_at10_R']:.3%}|{gain*100:+.3f}|")
    csv_write(OUT/'QUERY_AWARE_GAINS.csv',gains)
    lines+=['','Query-Aware严格使用query第10000:20000行训练，前10K测试；源ID不重叠，并过滤归一化后舍入5位与测试相同的训练行。Cov使用中心化二阶矩、分母n，按用户公式直接混合，不做trace归一化。查询使用原始归一化Q；R为base减所属中心。均值仅用于拟合协方差，评分继续使用正交旋转后的原query与残差并加中心分数。训练范围、保留ID、hash和协方差trace均单独保存。',
           '', '## 数据、验证与解释','','- 原始下载、FP32规范化文件、GT与分区缓存在`.cache/stpq/decoupled_v2/`，不提交Git。来源：[ANN-Benchmarks dataset construction](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py)。GIST原始来源TexMex，Deep为deep10M派生。新GT按cosine重算，不使用下载文件内的L2/其他库规模GT。',
           '- `DECOUPLED_V2_PROTOCOL.md`、每任务MANIFEST/PROGRESS/PCA、TRAIN_TEST_SPLIT/COVARIANCE（OOD）、GT_AUDIT/PREPARE（新增ID）及完整CSV可追溯。新数据分区耗时只记录准备过程，不作为正式构建性能比较。',
           '- FP32/FP16运算与GPU Tensor Core部署不等同；本轮只能判断候选质量、8-bit表示误差和压缩空间，尚未验证Top-R整理/精排的实际时间。',
           '- 当前没有修改原生产分区、量化、查询文件，没有实现STPQ CUDA。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'FINAL_AUDIT.json',dict(status='complete' if all(v=='complete' for v in states.values()) else 'partial',states=states,rows=len(allrows),expected_rows=sum(JOBS.values()),checks=checks,production_unchanged=unchanged))

if __name__=='__main__':main()
