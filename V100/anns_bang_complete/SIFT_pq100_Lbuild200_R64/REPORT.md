# SIFT BANG 完整 Recall 曲线

同一份 fresh BANG PQ100/R64/Lbuild200 索引，使用 `max(512,L+120,2L)` parent capacity；有效展示预算为 L=8…512。L=1/2/4 的原始尝试因 top-10 返回重复 ID 被排除，原始错误保留在 `RESULT.json`。

建索引耗时：364.453s（native/IO 328.923s，转换 35.023s，GPU准备 0.507s）。

|Batch|有效点|Recall范围|
|---:|---:|---:|
|1000|18|0.74860–0.99980|
|10000|18|0.75818–0.99958|

查询使用独立 query 前1000/10000、cosine 精确 GT、预热2次、3组×3次平均；同一索引上的全部有效点保留在 `SIFT_COMPLETE.json`。
