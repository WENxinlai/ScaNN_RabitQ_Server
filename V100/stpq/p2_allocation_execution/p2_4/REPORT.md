# p2_4

## P2-4：低维与外部验证

| DEEP config | Recall at64/128 | RMSE/native | Loss pp | Quality |
| --- | --- | --- | --- | --- |
| 32b8_64b8 | 0.81918 | 1.160 | 16.440 | False |
| 64b8_32b8 | 0.97301 | 1.197 | 1.057 | False |
| 32b9_64b7 | 0.81884 | 1.328 | 16.474 | False |
| 96b8 | 0.97900 | 1.178 | 0.458 | False |

补充group32 fallback：

| Method | top_c/R | Recall | RMSE/native | QPS | Resident MiB | Query extra MiB | Quality |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform8 group32 | 64/128 | 0.97933 | 1.147 | 126293 | 119.04 | 837.93 | False |
| Uniform8 single | 64/128 | 0.97900 | 1.178 | 114723 | 111.41 | 651.01 | False |

DEEP所有码长均除以原始96D，native实际128D padding只计入其真实常驻字节，不把它当作本方法可超8-bit的理由。group32临时解码在GPU查询计时内，紧凑索引常驻量与临时FP16工作区/查询峰值分别报告。OpenAI曲线位于p2_4/OPENAI。外部数据盘点未确认一个规则设计从未接触且具备独立base/query/GT的新增集合，因此独立外部验证仍待完成，没有重拆已有查询。
