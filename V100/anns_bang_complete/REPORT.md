# BANG T2I 单索引完整搜索预算扫描

本轮固定一份 fresh DiskANN graph/PQ 索引，resident 分配使用 `max(L+120,2L)`；扫描 L=16/24/32/48/64/80/96/128/160/192/224/256/320/384/448/512，batch=1000/10000。
图和 PQ 文件保存在 `index/T2I/`，后续扫描直接加载，不重复 CPU DiskANN 图/PQ 构建。

## 覆盖与失败

|Batch|有效点|失败点|Recall范围|
|---:|---:|---:|---:|
|1000|16|0|0.79130–0.99610|
|10000|13|3|0.78197–0.99572|

失败点保留在 `T2I.json`，没有写入零 QPS：

- batch=10000, L=96: `Upstream candidate capacity exceeded; result rejected`
- batch=10000, L=160: `Upstream candidate capacity exceeded; result rejected`
- batch=10000, L=192: `Upstream candidate capacity exceeded; result rejected`

## 索引校验

- graph SHA256: `b78a28631070d05777f342e0357ca256cdde7fdd7a99d1489475bc9f3418695c`
- PQ SHA256: `76953be39ec6b12c4c70c54931989ab15c6fe883b75310dde1d75193b42c83dc`
- base/query SHA256: `c6b1b8c71c98f6ea883c68f0bf5a22e924185d903d3c7a5d38269088d5284091` / `6f79098a3a0003310db20bbcdaf013ac8310c669a0d27faeda713a5f238a962c`
- 同一 graph/PQ 文件用于所有成功的 L 和两个 batch。

此结果用于补齐单索引曲线；batch=10000 仍有三个容量失败点，不能将连线称为已测点。
