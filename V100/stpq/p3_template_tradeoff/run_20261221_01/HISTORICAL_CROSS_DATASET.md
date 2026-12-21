# 跨集历史边界

| dataset | mode | dims | resident_mib | target | recall | qps | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COHERE | A | [192, 192, 384] | 763.435 | 0.96517 | 0.96651 | 338146 | PASSING_ARCHIVED_POINT |
| COHERE | B | [128, 64, 576] | 729.102 | 0.96517 | 0.9663 | 223558 | PASSING_ARCHIVED_POINT |
| GIST | A | [160, 448, 352] | 934.003 | 0.912 | 0.9123 | 329528 | PASSING_ARCHIVED_POINT |
| GIST | B | [128, 64, 768] | 892.041 | 0.912 | 0.9121 | 215358 | PASSING_ARCHIVED_POINT |
| OPENAI | A | [256, 768, 512] | 1508.47 | 0.97501 | 0.97538 | 311795 | PASSING_ARCHIVED_POINT |
| OPENAI | B | [192, 64, 1280] | 1405.47 | 0.97501 | 0.97506 | 211976 | PASSING_ARCHIVED_POINT |

来源为P2同预算有限oracle，当前P3没有重测Cohere/GIST；不能将其QPS与LAION新测值拼接为同期测量。OpenAI如完成本轮补充，另以OPENAI/目录为新证据。以上只是已归档有限候选，不是全局模板最优。
