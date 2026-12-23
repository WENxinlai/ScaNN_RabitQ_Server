from .analyze import *

def report():
    pts,beta,seg=gather()
    tbl,cv,rec=select(pts)
    best=rec['simplest']
    alt=rec['loose']
    assert best=='M1_CF_P11' and alt=='M1_R2.6_P11', 'Re-evaluate the narrative if the data change'
    by={r['spec']:r for r in tbl}
    short=dict(zip(DATASETS,['DBpedia','GIST','DEEP-256','Cohere','LAION S100']))
    text=[]
    w=text.append
    def table(header,lines):
        w('| '+' | '.join(header.split())+' |')
        w('|'+('---|'*len(header.split())))
        for line in lines:
            assert len(line)==len(header.split()),line
            w('| '+' | '.join(map(str,line))+' |')
        w('')
    def main(name,d=None):
        return [r for r in pts if r['spec']==name and r['target'] and (not d or r['dataset']==d)]
    def subset(d,b,k,fp):
        return next(r for r in seg if (r['dataset'],r['bits'],r['key'],r['select_fp32'])==(d,b,k,fp))
    def brief(x):
        v=by[x]
        return f"{v['worst_loss']:+.3f} / {v['worst_rmse_pct']:+.3f}% / {v['status']}"
    w("""# P6-3A v3 ｜ 固定切分的精度消融

## 工程结论

- 推荐 **M1 / CF / P11**。8-bit 用单档最大绝对值，4-bit 先搜索 9 个粗档，再补至多 4 个邻档。选码和偏置的计算都可用 FP32。五集九个主点都达到原绝对目标，最坏损失 0.010 pp，常驻字节不变。高精度回退保留原路径 G41 / G41 / P00。
- 540 个数据集与规格组合、1,512 个工作点全部执行。按 108 套统一规格计，严格通过 20 套，仅宽松通过 36 套，失败 52 套。以点估计验收。推荐方案仅 3/9 个主点的逐点 95% 损失区间上界不超过 0.02 pp，最坏上界 0.050 pp。现有证据不足以宣称统计上整体非劣。
- **最低档数取决于另一段**。保留 8-bit 的 41 档时，4-bit 单档 2.8×RMS 严格通过，但最坏 RMSE 增加 6.62%。8-bit 已简化为 M1 时，本次受测的单档、三档及五档均未严格通过。CF 是通过的最省档方案，不能据此断言所有 6–12 档算法都不可行。
- 两段各一档的宽松备选 M1 / R2.6 / P11 最坏损失 0.040 pp。DBpedia 限制此组合。M1 / R2.8 / P11 在 GIST 仅 9,119 个命中，低于 9,120 的绝对线。LAION S100 限制了 G3、G5 及单档 AbsMax 远尾。8-bit 的 4×RMS 在全部搭配中均未严格通过。
- 留一集重选后，3/5 个留出集严格通过。去掉 GIST 或 LAION 后选出的双单档规格分别在这两个集合失败。统一规格适合作为下一轮实现输入，仍需独立数据验证。本轮未实现融合编码器、未测性能，档数不代表加速比。

## 主点核查

下表每行的 Δ 为 B0 命中减变体命中，正值表示少命中。CI 以百分点为单位。""")
    base={(r['dataset'],r['top_c']):r for r in pts if r['spec']==B0}
    table('Dataset top_c/R/k Target B0 Recommended Δhits Loss_pp 95%CI_pp CI≤0.02 Coverage@R',[
        [short[r['dataset']],f"{r['top_c']}/{r['R']}/{r['local_k']}",r['target'],f"{base[r['dataset'],r['top_c']]['recall']:.5f}",f"{r['recall']:.5f}",r['net_lost'],f"{r['loss_pp']:+.3f}",f"[{r['lo95']:.3f}, {r['hi95']:.3f}]",r['ci_strict'],f"{r['coverage']:.5f}"] for r in main(best)])
    table('Dataset D1/D2/D3 MiB B0_RMSE Recommended_RMSE ΔRMSE Loose_ΔRMSE CF_avg Work_max Work_avg',[
        [short[d],'/'.join(map(str,DIMS[d])),f"{r['resident']/1048576:.3f}",f"{main(B0,d)[0]['rmse']:.7g}",f"{r['rmse']:.7g}",f"{r['rmse_pct']:+.5f}%",f"{main(alt,d)[0]['rmse_pct']:+.4f}%",f"{subset(d,4,'CF',1)['mean_count']:.4f}",r['work'],f"{r['effective_work']:.1f}"] for d in DATASETS for r in main(best,d)[:1]])
    w('Work 为 D2×n8 + D3×n4。CF 按有效候选数计，边界点少于 13 档。PyTorch 对越界槽计算后掩掉，未将槽数换算成时间。\n')
    w('### 压力点（不参与验收）\n')
    table('Dataset top_c/R B0 Recommended Loss_pp',[[short[r['dataset']],f"{r['top_c']}/{r['R']}",f"{base[r['dataset'],r['top_c']]['recall']:.5f}",f"{r['recall']:.5f}",f"{r['loss_pp']:+.3f}"] for r in pts if r['spec']==best and not r['target']])
    w('## B0–B8 与单因素对照\n')
    w('各单元依次给出九个主点最坏损失 pp、最坏相对 RMSE 增幅和整体判定。两类最坏值可能来自不同数据集。B0 的 P11 对照与 B1 的 P11 一致。\n')
    table('ID Mid Far Original/P10 P11',[[f'B{j}',*x.split('_')[:2],brief(x),brief(x[:-2]+'11')] for j,x in enumerate(MAIN)])
    w('### 固定精度 P11 下全部候选组合\n')
    table('4-bit 8b_G41 8b_M1 8b_R4.0',[[f]+[brief(spec(m,f,'P11')) for m in M] for f in F])
    w('### 只改计算精度\n')
    table('Mid/Far P00 P10 P01 P11',[[m+'/'+f]+[brief(spec(m,f,p)) for p in PREC] for m,f in [('G41','G41'),('M1','G41'),('M1','CF'),('M1','R2.6')]])
    attr=[]
    for m,f in itertools.product(M,F):
        sub={p:main(spec(m,f,p)) for p in PREC}
        for v,wv,x,y in zip(*(sub[p] for p in PREC)):
            assert len({(t['dataset'],t['top_c']) for t in [v,wv,x,y]})==1
            attr.append(dict(dataset=v['dataset'],top_c=v['top_c'],mid=m,far=f,selection_pp=wv['loss_pp']-v['loss_pp'],beta_pp=x['loss_pp']-v['loss_pp'],joint_pp=y['loss_pp']-v['loss_pp'],interaction_pp=y['loss_pp']-wv['loss_pp']-x['loss_pp']+v['loss_pp'],selection_rmse=wv['rmse']-v['rmse'],beta_rmse=x['rmse']-v['rmse'],joint_rmse=y['rmse']-v['rmse']))
    csv_write(OUT/'PRECISION_EFFECTS.csv',attr)
    w('对同一份码字和尺度只切换 β，主点最大绝对召回变化为 %.3f pp。β 对粗筛及最终排序的影响分列如下。'%max(abs(v['loss_pp']) for v in beta if v['target']))
    table('Dataset Min_TopR_overlap Max_order_change Max_abs_Δpp',[[short[d],f"{min(r['overlap_R'] for r in z):.9f}",f"{max(r['flip'] for r in z):.3%}",f"{max(abs(r['loss_pp']) for r in z):.3f}"] for d in DATASETS for z in [[r for r in beta if r['target'] and r['dataset']==d]]])
    w('## 最优截断分布与误差\n')
    w('ρ 为截断幅度相对最大绝对值的比。表中原始 41 档的并列率统计存在多个相同最高分的向量。末两列是在推荐方案下，与原版不同的标量码字比例及平均平方余弦损失。\n')
    table('Dataset Bits Median_ρ ρ=1 Tie Median_M/S Median_T/S Code_change Δcos²',[[short[d],b,f"{s['rho'][1]:.5f}",f"{s['rho1']:.4%}",f"{s['ties']:.4%}",f"{s['max_over_rms'][1]:.3f}",f"{s['cut_over_rms'][1]:.3f}",f"{z['changed_fraction']:.4%}",f"{z['objective_loss']:.3g}"] for d in DATASETS for b,key in [(8,'M1'),(4,'CF')] for s,z in [(subset(d,b,'G41',0),subset(d,b,key,1))]])
    w("""8-bit 原始赢家多数为最大绝对值。即便在 DBpedia，改成 M1 后约 5.48% 标量码改变，平均目标损失仍很小。4-bit 的最佳截断随数据集变化，DEEP 有较多并列，不能按直方图频次判断唯一最优档。原始 ρ 的完整序列和各段计数见锁文件及 SEGMENTS.json。R3set 按向量择优，与三个固定 α 的结果分开。

按推荐方案在全体 Top100 上的逐查询 RMSE 排序，比较最高十分位与其余查询中 Top10 有序 ID 发生变化的比例。各主点等权。""")
    table('Dataset Top_decile Other Top10_set_overlap',[[short[d]]+[f'{np.mean([r[k] for r in main(best,d)]):.4%}' for k in ['high_error_flip','rest_flip','overlap_10']] for d in DATASETS])
    w('LAION、DEEP 的高误差组排序更易变化，DBpedia 未呈现相同趋势。顺序变化也可能只发生在 Top10 内部，不能直接解释为掉召回。GIST 对第十名完全相同向量作补充匹配，推荐方案主点无额外命中，压力点多 1 个命中。主结论始终按严格 ID。\n')
    w('## 留一集重选\n')
    table('Held_out Four_set_choice Worst_loss_pp Status Local_diagnostic',[[short[r['held_out']],r['spec'],r['worst_loss'],r['status'],r['local_best']] for r in cv])
    w("""## 数值与复现边界

1. P6 提交 dd8f54e6，生产等价入口为 p6_build_profile/data.py 继承的 p3_template_tradeoff/data.py Context.materialize 和 index，量化调用 equal_bit_p06/codec.py 的 clip_block、pack 和 coordinates。P6 的等价编码入口 stpq.py 使用同一规则。五份冻结原生分区、PCA、数据版本和映射保持原样，LAION S100 沿用 FP16 归一化后保存的 FP32 输入。GIST 的 10 行零向量单列。
2. 原路径与隔离 B0 的全量字段、偏置、原始 ID、各点 Top-R 与 Top10 一致，P6 的 32 条冒烟 ID 哈希及全量归档命中数通过。原始 G41 从 0.55 到 1，ρ[j]=0.55+0.45j/40。M1 取全局序号 40，G3 取 0/20/40，G5 取 0/10/20/30/40。CF 粗档间隔 5，再搜索粗赢家左右各 1、2 个有效邻点。并列取原最小序号。RMS 使用未去均值的均方根，T=αS 可超过 M。R3set 按 2.6、2.8、3.0 顺序解平局。
3. 合并投影后 FP32 输入，FP16 头不变。最大值、步长和生成码字原本即为 FP32。步长 2T/2^b，零步长用 1 作除数。先 floor 再加半级数并饱和，半整数 w=u−(2^b−1)/2。最大化点积平方除以码字平方范数，单档仍按点积除以码字平方范数拟合 FP32 scale。零段 scale 为零。原本用 FP64 评分和拟合。P10/P11 改成 FP32，RMS 统计同选码归约精度。真打包 8-bit 每维一字节，4-bit 偶维低半字节、奇维高半字节。每次编码检查无损解包及尾块重算。
4. β 原本使用 FP64 归约。P01/P11 改为 FP32。先算 c 与 FP32 残差的内积，扣除旋转中心与实际半精度头段的内积得到 v。依次减中段、远尾的旋转中心与 w 的内积乘已存 FP32 scale。bh、bt 分别由 v、最终差值直接转半精度。bd 为两者回转 FP32 后求差再转半精度。GIST 存 bh、bt，模式 2 抵消 bh 并补偿头部查询舍入。其余存 bh、bd，模式 0。每组码字和尺度复用前后检查张量版本，前 8192 行另算偏置。缓存按数据、段、精度和候选集隔离。
5. 正式 CUDA 查询使用 P4 FP16 或 P1 生产 A。近邻误差沿用历史离线估计器，对全部精确 Top100 对作 FP32 点积、FP64 平方误差累加，使用 bh+bd。另列直接 bt 的 total_rmse，避免把 GIST 诊断列当成 CUDA 评分。TF32 和 FP16 降精度归约关闭。
6. 逐点使用整数命中计算。1K 的严格、宽松允许净少 2、5 次，10K 为 20、50 次，还要求达到原绝对目标及原存储、布局、有限值门槛。用配对命中差的经验多项分布做 2,000 次等价逐查询 bootstrap，种子 100。双侧百分位区间是逐点诊断，未做多重筛选校正。按最坏总档数、P11 优先、最坏损失、最坏 RMSE 相对增幅、锁中标签顺序选型。
7. 精度归因、全量指标、统计数组格式和复现命令见 README.md 与 REPRODUCE.md。测试向量使用合成输入。后续可共享一套参数化编码实现，直接写 8-bit 和成对 4-bit、按倒排位置写入并现场累加偏置。优先回归所有锁定主点、位序和舍入边界。未实测融合实现，也未从候选数推断速度。
""")
    (OUT/'REPORT.md').write_text('\n'.join(text))
if __name__=='__main__':report()
