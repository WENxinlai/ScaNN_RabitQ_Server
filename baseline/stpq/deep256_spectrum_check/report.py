"""Summarize spectral evidence without claiming retrieval or timing results."""
from .common import *
import csv
def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 names=['DEEP256','DEEP96','LAION_IMAGE','LAION_TEXT','OPENAI_ARXIV']
 data={n:read(OUT/(n+'.json')) for n in names}
 inventory=read(OUT/'SOURCE_INVENTORY.json')
 definitions=[('source_vector','centered','Source-vector covariance'),('normalized_vector','centered','L2-normalized covariance'),
  ('normalized_spherical_residual','centered','Spherical-residual covariance'),('normalized_spherical_residual','uncentered','Residual second moment')]
 rows=[]
 for n,r in data.items():
  for a,b,title in definitions:
   z=r[a][b]
   rows.append(dict(dataset=n,dimension=r['dimension'],spectrum=title,top10_pct=100*z['fractions']['0.1'],top25_pct=100*z['fractions']['0.25'],top50_pct=100*z['fractions']['0.5'],top75_pct=100*z['fractions']['0.75'],d90=z['widths']['0.9'],d90_fraction=z['widths']['0.9']/r['dimension']))
 with (OUT/'SUMMARY.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 dump(OUT/'RESULTS.json',dict(source_inventory=inventory,datasets=data,definitions=definitions))
 colors=['#0072B2','#D55E00','#009E73','#CC79A7','#222222']
 labels=['DEEP-256 (paper-linked)','DEEP-96 (ANN-Benchmarks)','LAION image','LAION text','OpenAI-ArXiv']
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':250})
 fig,axes=plt.subplots(2,2,figsize=(11,8))
 for ax,(a,b,title) in zip(axes.flat,definitions):
  for n,color,label in zip(names,colors,labels):
   r=data[n];y=r[a][b]['cumulative'];ax.plot(np.arange(1,len(y)+1)/len(y)*100,np.array(y)*100,label=label,color=color,lw=1.7)
  ax.set(title=title,xlabel='Retained dimensions (%)',ylabel='Cumulative spectral energy (%)',xlim=(0,100),ylim=(0,101));ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=8,loc='lower right')
 fig.suptitle('Base-only PCA spectra: dataset identity and residual effects')
 fig.text(.5,.01,'100K base samples, seed 100. Residuals: independent diagnostic spherical K=2000 / 20 iterations. No query/GT evaluation.',ha='center',fontsize=8)
 fig.tight_layout(rect=[0,.035,1,.96]);fig.savefig(OUT/'DEEP256_SPECTRA.png',bbox_inches='tight');plt.close(fig)
 def table(key):
  out='| 数据集 | D | 前25%维度能量 | 前50%维度能量 | 达90%所需维数 |\n|---|---:|---:|---:|---:|\n'
  for r in rows:
   if r['spectrum']==key:out+=f'| {r["dataset"]} | {r["dimension"]} | {r["top25_pct"]:.2f}% | {r["top50_pct"]:.2f}% | {r["d90"]} |\n'
  return out
 d=data['DEEP256'];o=data['OPENAI_ARXIV'];a='source_vector';b='centered'
 raw25=d[a][b]['fractions']['0.25']*100;raw50=d[a][b]['fractions']['0.5']*100
 res25=d['normalized_spherical_residual']['centered']['fractions']['0.25']*100
 text=f'''# DEEP-256 数据与谱核查

## 结论

1. 论文链接的DEEP为256D，和此前ANN-Benchmarks DEEP-96不同。原始归档、各成员文件及本轮抽样均有SHA-256，旧结果未覆盖。
2. DEEP-256原始向量前25%/50%维度解释{raw25:.2f}%/{raw50:.2f}%中心化方差；诊断球面残差前25%维度解释{res25:.2f}%。应分别判断原始谱与簇内残差谱，不能用前者直接保证STPQ粗筛质量。
3. 最近STPQ/P3的LAION是图像→图像：`img_emb_0.npy`前990448条base、后10000条query，512D；不是LAION-Text，也不是早期text→image OOD。谱样本仅来自base。
4. 本轮OpenAI对照是OpenAI-ArXiv，不是SAQ使用的DBpedia/OpenAI-3-large。因此这里只比较本项目数据的实测谱形，不宣称复现论文全部数据集或谱数值。
5. 按用户选择没有运行量化、Recall、RMSE或QPS，也没有据谱结果确定正式位宽模板。谱集中不等于在给定local_k/Top-R下召回必然合格。

## 数据源与样本

- DEEP-256：[CUHK GQR](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html)，下载URL与原始文件哈希见SOURCE_INVENTORY.json。
- [SAQ官方数据说明](https://github.com/howarlii/SAQ/blob/main/data/README.md)与MRQ论文实验脚注均引用此数据页。来源一致不等于已证明论文作者实际文件逐字节相同：其文件哈希未公开核对。
- [SAQ PCA实现](https://github.com/howarlii/SAQ/blob/main/python/pca.py)对base训练全维Faiss PCA，并保存旋转后的逐维方差；本轮为100K base抽样FP64统计，非逐位复现该实现。
- 对每份底库只选seed=100的100K非零行。LAION image/DEEP96/OpenAI-ArXiv的source-vector输入已是历史归一化缓存；LAION text和DEEP256按原始文件值统计，再另列统一L2归一化版本。
- 每集重新建立本轮诊断性样本球面分区，K=2000/20轮/seed100，不复用或覆盖生产分区。五集使用相同规则；不是历史完整base分区，也不是native cuVS分区。FP32聚类归约可有微小顺序波动，具体中心/标签哈希已封存。
- 残差协方差为 E[rrᵀ]−E[r]E[r]ᵀ；残差二阶矩为E[rrᵀ]。两种谱独立列出，所有矩阵和特征值计算使用FP64，关闭TF32。

## 原始/输入向量中心化谱

'''+table('Source-vector covariance')+'\n## 统一归一化后的中心化谱\n\n'+table('L2-normalized covariance')+'\n## 球面残差中心化谱\n\n'+table('Spherical-residual covariance')+'\n## 球面残差未中心化二阶矩谱\n\n'+table('Residual second moment')
 text+='\n## 文件形状与范数\n\n| 数据集 | base行数 | D | 有限性 | 零行 | 输入平均L2范数 |\n|---|---:|---:|---|---:|---:|\n'
 for n,r in data.items():text+=f'| {n} | {r["rows"]} | {r["dimension"]} | PASS | {r["zero_rows"]} | {r["source_norm"]["mean"]:.6f} |\n'
 text+='\n归档成员（query/GT仅检查文件与形状，不用于谱拟合）：\n\n'
 for r in inventory['members']:text+=f'- `{r["member"]}`：{r.get("rows","N/A")} × {r.get("dimension","N/A")}，{r["bytes"]} bytes。\n'
 text+='\n## 交付与限制\n\n`DEEP256_SPECTRA.png`为四联谱图；`SUMMARY.csv`是可复算汇总；`RESULTS.json`包含全谱、样本/分区哈希；`AUDIT.json`检查历史保护与本轮GPU释放。原始文件和诊断分区仅存本地独立.cache。未测检索性能，不能由此给出Mode A/B优劣或新的部署建议。\n'
 (OUT/'REPORT.md').write_text(text)
 print(table('Source-vector covariance'));print(table('Spherical-residual covariance'))
if __name__=='__main__':main()
