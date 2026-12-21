# LAION-Text 数据可用性

- 已发现 `/home/lwx/LAION/text_emb_0.npy`：1,000,448 × 512，FP16。
- 已有 Section 3 的 LAION_TEXT 簇内残差谱产物；它不是完整检索评测输入集合。
- 在 `LAION/`、`.cache/e2e_final/`、`.cache/stpq/` 已有数据及缓存中，未发现可与该文本底库配套核验的独立 query 与精确 GT。
- 图文配对向量的存在不能直接代替独立同模态查询与 GT。本轮没有重新拆分向量、下载数据或启动 LAION-Text 性能评测。
- 当前状态：**完整性能验证条件不足**。文件盘点与形状记录见 `SUPPLEMENTARY_DATA_INVENTORY.csv/json`；这是已搜索目录范围内的结论，不声称扫描了服务器所有挂载盘。
