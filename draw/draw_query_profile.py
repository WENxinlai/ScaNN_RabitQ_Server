"""Summarize P0 profiling; instrumentation timings are not QPS measurements."""
import csv
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'V100/query_optimization/20261008'
NAMES = dict(preprocess='Query preprocess', coarse='Coarse search', bias_cast='Bias / casts',
             static_counts_offsets='Static counts / offsets', task_routing='Task routing',
             static_id_cast='Static ID cast', scan_wrapper='Scan + allocation', final_merge='Final top-k')


def main():
    datasets = ['LAION','SIFT','T2I']
    rows = []
    for ds in datasets:
        d = json.loads((OUT/f'{ds}.json').read_text())
        assert d['status']=='complete' and len(d['measurements'])==6
        for r in d['measurements']:
            assert all(r['correctness'][k] for k in ['ids_equal','scores_equal'])
            means = {s:st.mean(v[s] for v in r['event_stage_ms']) for s in NAMES}
            total = sum(means.values())
            kernels = r.get('profiler_kernels',{})
            row = dict(dataset=ds,batch=r['batch_size'],top_c=r['top_c'],
                       target=r['selection'][0]['target'],recall=r['manual']['recall@10'],
                       manual_qps=r['manual']['qps'],manual_ms=1000*r['manual']['avg_time_e2e_s'],
                       continuous_ms=1000*st.mean(r['continuous_wall_group_s']),
                       split_plain_ms=1000*st.mean(r['split_uninstrumented_wall_group_s']),
                       event_total_ms=total,
                       pure_kernel_ms=sum(v['total_us'] for v in kernels.values())/1000,
                       fused_kernel_ms=sum(v['total_us'] for k,v in kernels.items() if 'kernel_fused_topk' in k)/1000,
                       static_percent=100*(means['static_counts_offsets']+means['static_id_cast'])/total,
                       routing_percent=100*means['task_routing']/total,
                       scan_percent=100*means['scan_wrapper']/total,
                       merge_percent=100*means['final_merge']/total,
                       **{f'{s}_ms':v for s,v in means.items()})
            rows.append(row)
    with (OUT/'STAGE_TIMES.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    colors=plt.get_cmap('tab10').colors
    fig,axs=plt.subplots(3,2,figsize=(14,12))
    for di,ds in enumerate(datasets):
        for bi,batch in enumerate([1000,10000]):
            ax=axs[di,bi]; rr=[r for r in rows if r['dataset']==ds and r['batch']==batch];x=np.arange(len(rr));bottom=np.zeros(len(rr))
            for j,s in enumerate(NAMES):
                yy=np.array([r[s+'_ms'] for r in rr]);ax.bar(x,yy,bottom=bottom,color=colors[j],label=NAMES[s]);bottom+=yy
            ax.set_xticks(x,[f"R≥{r['target']:.2f}\nc={r['top_c']}" for r in rr]);ax.set_ylabel('Stream elapsed time (ms)');ax.set_title(f'{ds} 1M, batch={batch}');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.968),ncol=4,frameon=False)
    fig.suptitle('Query stage diagnostics (instrumented; not QPS timing)',y=.995)
    fig.subplots_adjust(top=.89,hspace=.40,wspace=.22)
    fig.savefig(OUT/'QUERY_STAGE_TIMES.png',dpi=160,bbox_inches='tight');plt.close(fig)
    lines=['# 首轮查询耗时分析（P0）','',
      '2026-10-08；用户已确认。三数据集各1M，单卡V100 GPU0，独立query前1000/10000，cosine精确GT，k=10。每个数据集按历史cuda_cached_fused参数准备一次索引，所有诊断固定该索引；构建用于准备，不作为三次正式构建成绩。',
      '', '## 计时、验证与证据边界','',
      '- 仅选历史Recall≥.90/.95/.98最快点的top_c，六个组合/数据集，共18个。没有扩大搜索预算；本轮没有重测CAGRA。',
      '- 原manual函数（预处理均值+pipeline均值）作为主QPS，另以连续原调用的3×3同步墙钟交叉验证。预热2次，初始传输、GT、编译和构建排除。',
      '- 分阶段版本18/18与同一索引的原查询返回ID及分数逐位一致。生产integration_copy.py未改动。',
      '- 下表阶段占比来自9次CUDA event区间均值，包含GPU等待CPU发射的间隙；CUPTI单次trace中的纯kernel时间单列，不直接当作无插桩QPS。scan包含C++输出初始化和融合扫描/局部top-k。',
      '- 局部top-k融合在扫描kernel内，当前trace不能分离其占比；不能把scan全部归因于WMMA、共享内存或局部选择。',
      '- 每5秒GPU/进程/时钟/温度记录在*.gpu.jsonl；*.trace.json.gz保留完整trace；各JSON包含源码、数据、索引指纹、9次区间及3组墙钟。',
      '', '## 首轮未插桩请求时间与分阶段占比','',
      '首轮SIFT B10000/top_c20与T2I B10000/top_c160出现慢计时组；其下方复测表用于交叉判断，首轮数据保留。复测后部分SIFT毫秒级点仍有小幅波动，本轮用于瓶颈定位，不发布任何优化收益。', '',
      '| 数据集 | batch | top_c | 实际Recall | 主QPS(k) | 主计时(ms) | 连续调用(ms) | 静态准备% | 任务整理% | 扫描含局部top-k% | 最终合并% |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['batch']} | {r['top_c']} | {r['recall']:.5f} | {r['manual_qps']/1000:.1f} | {r['manual_ms']:.3f} | {r['continuous_ms']:.3f} | {r['static_percent']:.1f} | {r['routing_percent']:.1f} | {r['scan_percent']:.1f} | {r['merge_percent']:.1f} |")
    lines+=['','## 插桩扰动与kernel证据','',
      '| 数据集 | batch | top_c | 原连续(ms) | 拆分无events(ms) | event区间合计(ms) | CUPTI全部kernel(ms) | CUPTI融合扫描kernel(ms) |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['batch']} | {r['top_c']} | {r['continuous_ms']:.3f} | {r['split_plain_ms']:.3f} | {r['event_total_ms']:.3f} | {r['pure_kernel_ms']:.3f} | {r['fused_kernel_ms']:.3f} |")
    lines+=['','图：[阶段耗时](QUERY_STAGE_TIMES.png)。完整数值：[STAGE_TIMES.csv](STAGE_TIMES.csv)。',
      '', '复现：`CUDA_VISIBLE_DEVICES=0 bash baseline/run_query_profile.sh --dataset LAION --output <新目录>/LAION.json`；SIFT/T2I同理。结果文件禁止覆盖。汇总：TCR环境运行 `python draw/draw_query_profile.py`。', '']
    lines+=['## 异常组复核（保留首轮数据）','',
      'SIFT首轮部分计时组、T2I B10000/top_c160的首组显著偏慢。重建后对七个索引张量逐一校验SHA256完全相同，再运行无插桩复测；未重新选择搜索预算。下表同时保留两轮均值，不能据此宣称查询代码已加速。', '',
      '| 数据集 | batch | top_c | 首轮manual(ms) | 复测manual(ms) | 复测连续调用(ms) |',
      '|---|---:|---:|---:|---:|---:|']
    for ds in ['SIFT','T2I']:
        recheck=json.loads((OUT/f'{ds}_RECHECK.json').read_text())
        assert recheck['status']=='complete' and recheck['same_index_as_first_pass']
        for r in recheck['measurements']:
            first=next(v for v in rows if v['dataset']==ds and v['batch']==r['batch_size'] and v['top_c']==r['top_c'])
            lines.append(f"| {ds} | {r['batch_size']} | {r['top_c']} | {first['manual_ms']:.3f} | {1000*r['manual']['avg_time_e2e_s']:.3f} | {1000*st.mean(r['continuous_wall_group_s']):.3f} |")
    lines+=['', '## 实测后优先级与落地建议','',
      '主线调整为：①搜索kernel并发/共享内存；②静态元数据缓存；③任务整理；④Top-k专题优化。局部Top-k仍应在扫描kernel改造时一起诊断，当前未测出其独立耗时；最终merge占比小，暂不投入大规模重写。', '',
      '| 数据集 | 扫描阶段占比 | 静态准备占比 | 任务整理占比 | 最终merge占比 |',
      '|---|---:|---:|---:|---:|']
    for ds in datasets:
        rr=[v for v in rows if v['dataset']==ds]
        values=[f"{min(v[k] for v in rr):.1f}–{max(v[k] for v in rr):.1f}%" for k in ['scan_percent','static_percent','routing_percent','merge_percent']]
        lines.append('| '+ds+' | '+' | '.join(values)+' |')
    lines+=['',
      '- LAION：融合扫描约占95%–99%。即使其余阶段完全消除，按当前阶段占比推算整体也只有约1.01–1.05倍提升，无法填平与历史CAGRA约3倍的差距。因此优先实施簇×query tile任务拆分、D分块降低共享内存，分别消融再组合。',
      '- CUPTI捕获LAION融合kernel为128线程、80寄存器/线程、86016字节shared；共享内存确实限制每SM最多一个block。trace中的estimated achieved occupancy字段为0，不能作为真实占用率counter使用；6.25%是资源推导的理论上限。没有采集到访存带宽或Tensor Core利用率counter，尚不能断言kernel主要受访存、同步还是局部选择限制。',
      '- LAION B1000/top_c77的64query tile有效槽位利用率约47.8%，热点簇最多701个query；B10000/top_c180热点簇8994个query，需要同一block连续处理141个query tile。这些是任务统计，不等同于SM实测利用率。',
      '- SIFT小batch：静态准备约5%–7%，任务整理约8%–12%，适合随后缓存静态元数据、减少张量打包；静态缓存风险低，可作为独立小提交。先保留通用排序，确认整理仍是瓶颈后再引入GPU分桶。',
      '- 局部选择和WMMA融合在同一kernel；先在扫描改造中分析寄存器/同步，必要时做局部选择实现的等结果消融。当前没有证据支持它比并发改造更优先。',
      '- 本轮没有查询优化收益，也没有新CAGRA成绩；目标仍是保持相同候选和评分、逐阶段做同索引QPS–Recall回归。实施方案和执行参数变动按项目规则确认。',
      '', '## 归档说明','',
      '- LAION初版runner的trace路径记录出现相对/绝对路径异常；trace与kernel时间已正常保存，仅修复JSON路径记录，原错误留在trace_path_recording_error_repaired字段。实际运行代码快照为PROFILE_RUNNER_INITIAL.py，哈希匹配日志。SIFT/T2I运行修复后的runner。',
      '- 使用了工作区既有的cached+fused构建实现；其部分源码属于此前未提交工作。本轮记录源码哈希并保留这些改动，提交只包含分析脚本、结果和文档，不代为提交原建索引修改。',
      '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('Wrote 18-case CSV, PNG and report')


if __name__=='__main__':main()
