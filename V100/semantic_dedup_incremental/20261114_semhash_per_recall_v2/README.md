# SemHash按每个实测recall合并

依据用户更正：同一个recall只保留中位QPS最高的真实配置，不同recall位置全部保留，不做跨recall的Pareto筛选。相同recall和QPS完全并列时按M、搜索预算升序选一个。

合并skip exact CPU M4/8/16，各5档搜索预算，每批15个原始配置；所有点满足精确率99.9%门槛。主图只用原始实测坐标，按recall升序连接，无补点、无外推。选后曲线允许随recall上升而局部QPS上升。连线只帮助读图，不代表新增测试结果。

不同M各自构建索引，初始准备成本单列；其他三方法的坐标、误差条和顺序沿用原图。原前沿版及历史图保留，本轮无新性能评测。

CONFIGURATIONS.csv保留全部402配置，SEMHASH_POINT_SELECTION.csv保留135个SemHash配置及是否显示，POINT_COUNTS.csv记录九组点数，STATISTICS_AUDIT.csv复核675次正式测量统计。SEMHASH_ALL_M图分M显示全部配置。dominated_by仅为审计诊断，不参与本版筛选。
