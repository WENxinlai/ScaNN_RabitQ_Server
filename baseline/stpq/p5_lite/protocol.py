from .common import *
TEXT='''# P5-Lite 冻结协议

## 目的与边界
仅方案二：base-only 共享前缀 Coverage 选择 D1，整数显存预算选择 D2/D3；
主方法每档只编码一个最终 [16,8,4] 索引。无候选量化回放、GPU成本模型、
逐候选建库选型、在线校准。验证参考的建库/扫参与主方法成本分开。

## 输入、防泄漏及形状
DEEP256、DBPEDIA、COHERE、GIST、LAION_S100/S101/S102；只读原生cuVS K2000
分区、归一化FP32底库、残差未中心化二阶矩PCA。索引包含原始ID映射及零向量。
选择进程仅接收独立 SELECTOR_INPUTS，不读取正式query/GT或历史性能/赢家。
全部7个选择锁定并哈希后，正式评测进程才允许打开正式query/GT。
参考池在校准前锁定：P4指定7/6/3个A，加P1/P2同分区有正式测试记录的全部A；
再并入本轮自动选择，去重。保留失败点。不能依据正式结果修改主选型。

## 主校准
seed100，PCG64 无放回抽512条非零base，前256条为主样本，前128/全部512嵌套。
top_c64/R128，local_k GIST16、其余32。路由沿用FP32 L2。
自身原始ID在每一级截断前排除，其他重复保留。
G_probe为全部被探测向量FP32内积精确Top10（TF32关闭），不是全库GT。
一次前缀扫描输出32至min(256,D-64)各32D宽度的每簇local_k，再跨簇Top128。
FP16 operands、FP32 accumulation，逐宽度独立FP16 beta_head；路由分仅加一次。
选 Coverage>=.990 且预算内存在合法形状的最小h，不假设单调。
预算为native实际常驻字节100%/120%，整数计算；B=max(8,B_min(h))，
m从公式最大值向下按32搜索，三段非空、支持形状、实际resident<=cap。
显存含全部码字、8B scales、4B biases、P'、中心、offsets、ID和padding。
校准拒选不回退到历史切分、不提高预算。

## 独立诊断
逐宽与生产Stage1（仅加自身排除的已审计验证器）比较候选及Coverage，
平均Coverage差<=.05pp。独立验证器计算全库精确Top10，分离路由损失。
单因素：128/512样本、gamma.995、seed42/2026、32/64和96/256预算。
不逐敏感性配置建库，不从诊断挑主结果。

## 查询与参考
DEEP/DBPEDIA完整1K，COHERE及三个LAION完整10K，GIST1K。
top_c=4/8/16/24/32/48/64/96/128/256/512/1024/2000。
R：DEEP/DBPEDIA32/64/128/256，COHERE32/64/128，GIST16/32/64/128，LAION128/256。
local_k=32（GIST16）。过滤top_c*local_k<R。两基线仅扫描top_c。
固定64/128另列。历史曲线仅协议、输入和偏置模式一致时复用，缺点补测。
每档各目标先求跨索引QPS上界，再选覆盖所有目标、最差保持率最大的固定索引Oracle。
平局按小显存、h、m。缺参考点称已测最佳，不称完整网格Oracle。
主目标：DEEP/DBPEDIA.95/.97；COHERE.96517；GIST.912；LAION.95/.95814/.97。

## 正式计时（用户已确认）
独占V100，竞争组同卡；GPU FP32 query→GPU原始Top10 IDs，包含所有在线步骤，
排除建库/JIT/传输/GT，正式检索不读FP32底库。
正反序5轮，每时段2预热+3同步wall-clock，10组均值中位数/IQR。
锁定自动点、固定索引Oracle点、cuVS及64/128后独立交错复测；速度按时段配对，
质量按query配对，bootstrap2000 seed100。阶段CUDA事件另采。
正式速度比只用本轮复测，禁止与历史QPS拼接。

## 成本（用户已确认）
1完整预热+5次配对：缓存同一分区/PCA，手动同切分编码 vs 新校准+一次编码。
采样、路由、probe GT、共享前缀、Top-R、预算、传输同步分项计时，并报峰值。
独立测新分区/PCA准备成本，只作成本诊断，不替换冻结输入；分项合计明确标注，
不称单次端到端实测。验证、敏感性、参考扫参成本单列。
相同索引内容共用生产查询入口，核验ID，不复制同一计时样本冒充两独立组。

## 验收与交付
各预算每个划分固定一套索引覆盖全部主目标，逐目标吞吐/固定Oracle>=90%，
另报95%比例。cuVS双方达目标且速度比95%CI下界>1才称提速。
旧8bit/RMSE门槛仅诊断。低于1s及额外<=10%为探索目标，允许失败。
区分执行完成、方法通过、拒选、参考无解、未测。PNG+PDF按用户要求输出。
所有代码及结果仅本轮目录。提交排除大缓存、数据、编译物和无关修改。
'''
def main():
 p=OUT/'PROTOCOL.md';assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True);p.write_text(TEXT)
 dump(OUT/'APPROVAL.json',dict(formal_timing_approved=True,time=time.time(),source='User explicit confirmation of all three protocols; oracle includes automatically selected cuts; extra non-DEEP96 cleanup awaits separate approval'))
if __name__=='__main__':main()
