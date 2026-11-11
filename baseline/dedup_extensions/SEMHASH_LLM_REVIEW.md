# SemHash 与 SemHash-LLM 身份核对（2026-11-11）

- 本项目实测是MinishLab的SemHash0.5.0，官方仓库https://github.com/MinishLab/semhash ，固定提交19f9c590913eac243cba2ab2c9a89e45082a16df；调用预计算向量输入及USearch跨集合查重。已安装来源、实际代码及版本见20261111_sift_integration_v1。
- 用户提供的SemHash-LLM论文：https://arxiv.org/abs/2607.01601 ，2026-07-02 v1，作者Xinyi Fang、Kejian Tong、Jiabei Liu、Tao Ning、Yuhang He。HTML全文https://arxiv.org/html/2607.01601v1 。PDF超出网页工具大小限制，使用同一v1的官方HTML全文核查。
- 论文方法结合字符/token/文档多粒度信息、学习语义投影哈希、attention-weighted MinHash、对比边界学习及选择性LLM判断；与本项目测量的MinishLab向量索引库是不同工作。
- arXiv摘要页和HTML正文未找到作者发布的代码仓库链接。HTML页面出现的GitHub链接指向arXiv排版问题/LaTeXML工具，不是论文实现。按标题、arXiv编号及作者结合GitHub/open-source关键词检索，也未定位到可核实的官方实现。
- 结论限定：截至核查日期，暂未找到官方开源实现；不能据此断言永远未开源或不存在其他发布渠道。未下载或实现该论文，不把当前SemHash结果归属于SemHash-LLM。
- 按论文描述，其完整重复判断依赖原文本和学习/LLM模块，不能直接把SIFT预计算向量阈值任务当成其完整评测；若后续找到代码，需要单独核对适用输入与候选检索模块。
