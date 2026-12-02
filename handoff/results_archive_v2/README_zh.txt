完整合成记录测试包 v2

服务器：/root/blockdata/qawm-paper-results/synthetic-v2-20261106

详细说明与命令见 TEST_PACKAGE_GUIDE_zh.txt。

synthetic/aggregates 和 synthetic/pairs 是已有论文模拟图表的原始汇总来源。
synthetic/full_records 是新增的三个回合、候选预测、接触力、预算和训练格式样例。
两类数据分别索引；新增样例不是原成功率的逐回合展开，不用于论文统计。

所有新增 HDF5 与 JSONL 明确标记 synthetic；单回合校验必须显式 --allow-synthetic。
运行 python3 scripts/validate.py 检查归档，运行已有 Isaac Python 环境的 scripts/validate_fixtures.py 检查新增记录。
运行 scripts/recompute.py 和 scripts/reproduce_figures.py 复算原模拟图表。

本包保持 v1 原始数值及真实记录缺项清单；不覆盖 v1 目录，不修改正式实验账本。
