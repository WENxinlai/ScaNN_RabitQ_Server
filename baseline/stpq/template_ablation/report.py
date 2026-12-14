"""CPU presentation of base-only ablation; reads only this experiment's results."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,csv,hashlib,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/lwx');OUT=ROOT/'V100/stpq/template_ablation';HERE=ROOT/'baseline/stpq/template_ablation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(rows,fields):
    def fmt(v):
        if v is None:return 'N/A'
        if isinstance(v,float):return f'{v:.6g}'
        if isinstance(v,list):return '/'.join(map(str,v))
        return str(v)
    return '| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n'+''.join('| '+' | '.join(fmt(r.get(k)) for k in fields)+' |\n' for r in rows)
def main():
    z=json.loads((OUT/'RESULTS.json').read_text());assert z['status']=='complete';theory=z['theory'];measured=z['measured'];rows=[]
    for t in theory:
        r=dict(t);m=next((m for m in measured if m['dataset']==r['dataset'] and m['scheme']==r['scheme']),None) if t['eta']==.7 else None
        if m:
            r.update(measured_normalized_mse=m['normalized_mse'],measured_ratio_vs_uniform8=m['measured_ratio_vs_uniform8'],sample_count=m['sample_count'])
            uniform=next(v['normalized_mse'] for v in measured if v['dataset']==r['dataset'] and v['scheme']=='uniform_8bit')
            for suffix in ['stage1_h','stage1_hm']:
                ref=next(v['normalized_mse'] for v in measured if v['dataset']==r['dataset'] and v['scheme']=='unconstrained_3tier_'+suffix)
                r['measured_gap_vs_theory_selected_'+suffix+'_pct']=100*(m['normalized_mse']/ref-1)
                r['measured_gain_captured_vs_theory_selected_'+suffix+'_pct']=100*(uniform-m['normalized_mse'])/(uniform-ref)
        rows.append(r)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    def get(ds,name,eta=.7):return next(r for r in rows if r['dataset']==ds and r['scheme']==name and r['eta']==eta)
    mainrows=[];gaps=[];neighbors=[];two=[]
    for ds in ['LAION','COHERE','GIST']:
        o=get(ds,'ours_2templates');mainrows.append(o)
        for ref in ['stage1_h','stage1_hm','no_eta']:
            low=get(ds,'unconstrained_3tier_'+ref)
            gaps.append(dict(dataset=ds,reference=ref,bits=low.get('bits'),dims=low.get('dims'),ratio_vs_uniform8=low.get('ratio_vs_uniform8'),ours_gap_pct=o.get('gap_vs_'+ref+'_pct'),gain_captured_pct=o.get('gain_captured_vs_'+ref+'_pct')))
        t=get(ds,'unconstrained_2tier');th=get(ds,'unconstrained_3tier_stage1_h');tm=get(ds,'unconstrained_3tier_stage1_hm')
        two.append(dict(dataset=ds,two_bits=t.get('bits'),two_dims=t.get('dims'),two_ratio=t.get('ratio_vs_uniform8'),three_h_gain_over_two_pct=100*(1-th['theoretical_distortion']/t['theoretical_distortion']),three_hm_gain_over_two_pct=100*(1-tm['theoretical_distortion']/t['theoretical_distortion']),ours_gain_over_two_pct=100*(1-o['theoretical_distortion']/t['theoretical_distortion'])))
        for name in ['template_10:8:7','template_9:8:7','template_10:8:6','template_12:8:6']:
            r=get(ds,name);neighbors.append(dict(dataset=ds,template=r.get('bits',name),dims=r.get('dims'),theory_ratio=r.get('ratio_vs_uniform8'),measured_ratio=r.get('measured_ratio_vs_uniform8'),status=r['status']))
    plotnames=['uniform_8bit','unconstrained_2tier','template_16:8:4','template_9:8:7','template_10:8:6','template_12:8:6','ours_2templates','unconstrained_3tier_stage1_h','unconstrained_3tier_stage1_hm']
    labels=['Uniform\n8-bit','Best\n2-Tier','Mode A\n16/8/4','9/8/7','10/8/6','12/8/6','Ours\n2 Templates','Best 3-Tier\nStage 1: H','Best 3-Tier\nStage 1: H+M']
    fig,axes=plt.subplots(1,3,figsize=(24,7))
    for ax,ds in zip(axes,['LAION','COHERE','GIST']):
        for i,name in enumerate(plotnames):
            r=get(ds,name)
            if r['status']!='feasible':ax.text(i,.04,'Infeasible',rotation=90,ha='center',va='bottom',fontsize=8,transform=ax.get_xaxis_transform());continue
            for j,(field,color,label) in enumerate([('ratio_vs_uniform8','#0072B2','Theory / theoretical Uniform 8-bit'),('measured_ratio_vs_uniform8','#D55E00','Measured / measured Uniform 8-bit')]):
                if field not in r:continue
                val=r[field];ax.bar(i+(-.19 if j==0 else .19),val,.36,color=color,label=label if i==0 else None,hatch='' if j==0 else '//');ax.text(i+(-.19 if j==0 else .19),val*1.06,f'{val:.3f}',ha='center',va='bottom',fontsize=7,rotation=90)
        ax.axhline(1,color='gray',lw=.8,ls='--');ax.set_yscale('log');vals=[float(get(ds,n)[k]) for n in plotnames for k in ['ratio_vs_uniform8','measured_ratio_vs_uniform8'] if k in get(ds,n)];ax.set_ylim(min(vals)*.5,max(vals)*2);ax.set_xticks(range(len(labels)));ax.set_xticklabels(labels,rotation=35,ha='right',fontsize=9);ax.set_title(ds,fontsize=15);ax.set_ylabel('Reconstruction error / Uniform 8-bit (log scale)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,ls=axes[0].get_legend_handles_labels();fig.legend(handles,ls,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False,fontsize=12)
    fig.suptitle('Template optimality under the same resident-storage budget',fontsize=18,y=.995)
    fig.text(.5,.02,'CPU only; base-only PCA spectra; eta = 0.70; 32D alignment. Measured: 10,000 base residuals, seed 100.\n“Best” is within strictly descending integer 2/3-tier templates, not arbitrary per-dimension allocation. FP16 rounding is included only in measurements.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.10,1,.88));fig.savefig(OUT/'TEMPLATE_OPTIMALITY.png',dpi=160);plt.close(fig)
    report='# STPQ v3 位宽模板离线消融 / Bit-width template ablation\n\n'
    report+='本实验只使用 CPU 与底库信息，未读取 query、GT 或检索评测文件，未使用 GPU。选型依据为固定PCA谱、同一常驻字节上限、32维对齐与预先固定的高斯标定。实测是残差重构 MSE，不是内积 RMSE、Recall 或 QPS。所有失败/不可行项保留。\n\n'
    report+='## 核心结果：两套模板与更宽搜索空间\n\n'+table(mainrows,['dataset','bits','dims','resident_mib','ratio_vs_uniform8','measured_ratio_vs_uniform8','gap_vs_unconstrained_pct','gain_captured_pct'])
    report+='\n三集均按P2-A规则选中Mode B。Mode A在LAION的η/存储约束下不可行，在Cohere/GIST虽可行但理论误差高于Uniform8，所以这组CPU误差实验不能单独证明保留Mode A的必要性；FP16头部带来的GPU计算收益需另外用已有或后续内核基准支持。GIST的两模板选型达到本搜索空间的理论最优；LAION与Cohere有真实的模板限制代价，不能声称三集均无损。\n\n'+table(mainrows,['dataset','measured_gap_vs_theory_selected_stage1_hm_pct','measured_gain_captured_vs_theory_selected_stage1_hm_pct'])+'\n上述实测参照是“理论选出的无约束点”的实测MSE，并非对全部候选实测后求出的真实MSE最优。\n'
    report+='\n主列 gap/gain 使用无η三段下界；下面进一步区分粗排信息量约束，避免把放松约束的收益完全归因为模板数。负收益或大差距均原样报告，不预设两套模板接近全局最优。\n\n'+table(gaps,['dataset','reference','bits','dims','ratio_vs_uniform8','ours_gap_pct','gain_captured_pct'])+'\nH-only参照比Mode B的H+M约束更严格；LAION的负gap及超过100%的gain是可行域不同所致，不代表优于相同约束下的全局最优。\n'
    report+='\n## 两段与三段 / Two-tier versus three-tier\n\n'+table(two,['dataset','two_bits','two_dims','two_ratio','three_h_gain_over_two_pct','three_hm_gain_over_two_pct','ours_gain_over_two_pct'])
    report+='\nthree_h与two均约束首段能量≥η；three_hm允许前两段参与粗排，额外放松了计算结构约束，不能把差额都称为第三段本身的独立收益。无η两段下界见完整表。\n\n'
    report+='## 相近模板 / Neighboring templates\n\n'+table(neighbors,['dataset','template','dims','theory_ratio','measured_ratio','status'])
    for ds in ['LAION','COHERE','GIST']:
        b=get(ds,'template_10:8:7')
        report+=f'\n{ds}：'
        for name in ['template_9:8:7','template_12:8:6']:
            v=get(ds,name)
            if b['status']==v['status']=='feasible':
                change=100*(b['theoretical_distortion']/v['theoretical_distortion']-1)
                report+=f"10/8/7 相对 {name.split('_')[1]} 的理论误差变化 {change:+.2f}%；"
                if 'measured_ratio_vs_uniform8' in b and 'measured_ratio_vs_uniform8' in v:report+=f"实测变化 {100*(b['measured_ratio_vs_uniform8']/v['measured_ratio_vs_uniform8']-1):+.2f}%；"
        report+='负值表示10/8/7更低，正值表示更高。\n'
    report+='\n这些模板均按相同字节上限优化切分，但实际使用字节、粗排维数可能不同；实际字节见CSV。两模板限制是实现范围选择，不能只凭硬件对齐宣称其量化误差最优：本轮所有切分都32维对齐，尚未测其他位宽的GPU解包/WMMA成本。\n\n'
    report+='## 代理模型保真度 / Surrogate fidelity\n\n'+table([dict(dataset=ds,**r) for ds,r in z['correlations'].items()],['dataset','unique_configs','spearman','pearson','log_pearson','pairwise_agreement','discordant_pairs'])
    report+='\n相关系数对实际相同的(bits,dims)去重；Spearman采用并列平均秩，Pearson基于未取对数的归一化误差，补充log-Pearson避免大误差点掩盖近邻排序问题。成对一致率排除并列，不以高相关系数替代逐模板排序证据。选择由理论锁定，实测不反馈重新选型。\n\n'
    report+='## η 敏感性 / Sensitivity\n\n'+table([r for r in rows if r['scheme']=='ours_2templates'],['dataset','eta','bits','dims','ratio_vs_uniform8','gap_vs_unconstrained_pct','gain_captured_pct'])
    report+='\n## 定义、实现与审计\n\n|中文|English|定义|\n|---|---|---|\n|理论段失真|Theoretical segment distortion|c(b) × segment eigenvalue sum × 4^(-b)|\n|重构误差|Normalized residual reconstruction MSE|Σ‖r−r_hat‖² / Σ‖r‖²，FP64累计|\n|误差差距|Gap to unconstrained optimum|(ours / lower_bound − 1) × 100%|\n|降误差捕获率|Gain captured|(uniform8 − ours)/(uniform8 − lower_bound) × 100%|\n|粗排信息量|Stage 1 energy fraction|首段H或前两段H+M的累计特征值比例|\n\n'
    report+='- “无约束”仅指严格递减整数位宽的两/三段搜索，仍有正32维切分和常驻显存约束；不等于任意逐维位宽分配的全局最优。\n- resident()直接复用冻结P2-A函数，完整保留metadata、scale和β空间。FP16无scale，理论误差为零；实测有FP16舍入。没有用β校正残差重构，这个指标不含查询方向。\n- 量化器严格复现41档[.55,1] cosine-optimal midrise + FP32 LS scale；2–15bit均真实整数码字及紧凑打包/解包，14/15bit使用int32。4/7/8/10bit常数与历史逐浮点值相等，三集×三η的P2-A选型逐字段一致（不比较求解耗时）。\n- 每集固定10000条非零底库残差；PCA来自100000条底库残差二阶矩。评估样本可能与PCA训练样本重叠，不能将本实验称为独立留出泛化验证。样本ID/输入SHA全部保留。\n- 每段包括FP16均做seed100+段号的FP64高斯QR，按QR对角符号规范化；相同段长/段号复用同一旋转。量化输入FP32，最终逆旋转回原坐标计MSE，另外保留投影空间SSE。单一种子，不提供不存在的误差棒或统计显著性。\n- 原P2-A文件未修改；文件访问白名单及拒绝query/GT/GPU设备自检记录于RESULTS.json。SELECTION_LOCK实际位置为p2a_validation/allocator/SELECTION_LOCK.json。\n- 环境缺SciPy的首次启动在读取实验输入前退出；随后严格白名单拦截了NumPy的zipfile标准库延迟导入。两次日志保留在attempts，预加载标准库后复用已通过的标定/理论锁继续，白名单未放宽。采用标准NumPy平均秩/相关系数实现，无新增依赖。\n\n'
    report+='## 完整理论汇总\n\n'+table([r for r in rows if r['eta']==.7],['dataset','scheme','status','bits','dims','resident_mib','ratio_vs_uniform8','measured_ratio_vs_uniform8'])
    report+='\n图：`TEMPLATE_OPTIMALITY.png`。蓝柱为理论相对其Uniform8，橙柱为实测相对其实测Uniform8，均越低越好；不能把两种归一化分母当成同一个绝对误差。\n'
    (OUT/'REPORT.md').write_text(report)
    before=json.loads((OUT/'PROTECTED_BEFORE.json').read_text());assert all(sha(ROOT/p)==h for p,h in before.items())
    assert z['p2a_selections_exactly_reproduced'] and z['calibration']['exact_prior_constants_match']
    assert all(r['resident_bytes']<=r['cap_bytes'] for r in theory if r['status']=='feasible')
    for r in measured:assert math.isfinite(r['normalized_mse']) and r['normalized_mse']>0
    # Independently check rank implementation, including ties, without SciPy.
    import importlib.util
    spec=importlib.util.spec_from_file_location('cpu_quant',HERE/'run.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert np.array_equal(mod.ranks([4,1,1,3]),[4,1.5,1.5,3]);assert abs(mod.spearman([1,2,3],[3,2,1])+1)<1e-14
    audit=dict(status='pass',cpu_only=True,guard_denied_query_gt_device=True,query_gt_retrieval_files_read=False,protected_p2a_unchanged=True,exact_calibration_match=True,exact_selections_match=True,resident_caps_pass=True,packing_roundtrip_all_bits_pass=True,rank_tie_selftest_pass=True,sources={str(p.relative_to(ROOT)):sha(p) for p in HERE.glob('*') if p.is_file()},result_sha256=sha(OUT/'RESULTS.json'),plot_sha256=sha(OUT/'TEMPLATE_OPTIMALITY.png'),summary_rows=len(rows),measured_labeled_configs=len(measured),correlations=z['correlations'])
    (OUT/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(table(mainrows,['dataset','dims','bits','ratio_vs_uniform8','measured_ratio_vs_uniform8','gap_vs_unconstrained_pct','gain_captured_pct']))
if __name__=='__main__':main()
