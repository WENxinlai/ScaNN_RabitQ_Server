# cuVS编码器与现有GPU查询kernel的交叉实验

方案：[PROTOCOL.md](PROTOCOL.md)。结果目录：`V100/rabitq_comparison/20261124_encoder_transfer_v1/`。

## 运行位置

- `bridge.cu`：C ABI借用GPU指针，调用本地cuVS `IVFGPU::construct_on_gpu`；GPU解包1+7 bit到完整uint8，恢复原始样本顺序；利用公开rotator从单位矩阵取得实际旋转矩阵。
- `adapter.py`：跳过原生接口不能处理的空簇，保留每向量原中心；转换校正参数，按共同簇顺序重排，形成现有kernel的输入。所有转换计入准备时间。
- `validate.py`：独立FP64编码/因子核验、稠密评分与top10边界核验、原生产函数一致性、故意损坏参数的反例；覆盖空簇、零残差、尾块。
- `worker.py`：每种表示3次准备，保留第一份索引用于完整查询；全部历史预算、两个batch、固定候选诊断和原始点。
- `suite.py` / `launch.py`：单GPU监测、独立进程串行、后台session、源文件指纹锁、失败不覆盖。
- `summarize.py`：从全部原始数据重新计算统计并生成PNG、CSV和报告。

环境：TCR Python/PyTorch运行查询；C ABI库由`cuvs_bench_env`编译器链接已有`cuvs_rabitq/cpp/build/libivf_rabitq.a`。没有修改第三方源码或生产查询kernel；保留原已接纳实现及原FP16消融。

```bash
/home/lwx/.conda/envs/TCR/bin/python -m baseline.rabitq_encoder_transfer.compile
CUDA_VISIBLE_DEVICES=1 PATH=/home/lwx/.conda/envs/TCR/bin:$PATH TORCH_CUDA_ARCH_LIST=7.0 \
  /home/lwx/.conda/envs/TCR/bin/python -m baseline.rabitq_encoder_transfer.validate
/home/lwx/.conda/envs/TCR/bin/python -m baseline.rabitq_encoder_transfer.launch
```

启动前确认对应GPU空闲。现有完成目录禁止直接覆盖；新评测需要独立目录并按项目规则确认范围。

## 解释边界

cuVS参数`frescale=-2L/g`转换为我们需要的`L`与`1/g`；扫描使用我们的内积公式。原生L2的加法因子保留在审计样本中，不插入当前IP评分；此实验没有运行cuVS原生LUT16查询。

公共t有原生时间随机性；三次准备的实际编码/旋转指纹与10K审计样本均保存，查询固定使用第一次，未择优。缓存只留本地，不提交Git。

准备表为实际适配流水线成本，含共同排序/context。T2I生产查询不使用context，但本适配器建立它以便诊断；该单列开销仍保守计入表中四种方法的准备总时间。`representation_s`可直接查看不含共同排序/context的表示准备成本。显存表清点各自常驻数据；没有把四表示同时驻留的进程占用当成任何一方法峰值。
