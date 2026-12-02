2026-11-09 当前来源说明
论文定量汇总按团队核对结论表述为实验结果；本包补建回合、轨迹、评分张量和计时样本标为重建副本，机制时间线标为人工示意。原始执行日志由团队另行保存。重建副本的数值复算不等于原始执行核验。未执行模型、GPU、Isaac或真实计时等字段保持原值。

2026年11月8日来源修订
团队确认补充材料定量汇总为真实实验结果。raw目录保留重建副本、解析曲线和机制示意的实际来源；原始执行日志由团队另行保存。验证PASS仅表示数值、哈希和字段一致，不表示重新执行了训练、原生量化内核或Isaac。旧来源枚举为副本接口标识，详见PROVENANCE_CORRECTION.json。

历史说明（来源表述以上述修订为准）
QAWM Contact 附录重建设计包 v13
本包补建记录使用 RECONSTRUCTED_DESIGN_V13，服务于已核对实验汇总的复算；解析曲线和人工示意按各自用途保存。副本不是原生训练、GPU内核或Isaac执行日志。

内容
A 任务尺寸、成功判据、假设黏附力曲线
B 三项贡献的实现说明、拟定训练配方与消融定义
C 接触信念时间曲线、匹配窗口多步预测
D QAT精度比较、候选排序与预算时间线
E 既有配对计数、相反动作示例与失败机制示意
F 视频说明、数据格式、复算和来源记录

使用
补建数据生成程序已从当前交付移除；使用现有记录进行复算。论文目录入口为 scripts/verified_results.py，各结果包入口为 verify.py。
python render.py      从保存副本生成7张图、2张统计表和摘要
python verify.py      原v126评分器逐回合复算并校验所有统计
python export_episode.py v13/qat/4/000 --out /tmp/qawm-v13-example

依赖 Python 3、numpy、matplotlib。重建记录为gzip JSONL与NPZ；全部SI单位。
raw/qat_episodes.jsonl.gz 包含5精度×128回合、136850条诊断状态。
raw/predictions.npz 包含4变体、128匹配窗口、4时域的目标/预测位置及接触事件。
raw/quantization.npz 包含同128×16候选银行、5精度评分和未来位置、重建延时及内存。
raw/timeline.npz 包含221个控制时刻的接触得分、事件、36维utility与选择、H/K/精度/成本。
raw/paired_trials.jsonl.gz 保留既有640个方法级配对结果及成员标志。
raw/paired_example.npz 是单独的说明性分支，不冒充统计配对的原生分叉执行。
raw/failure_examples.jsonl.gz 是4类说明性失败曲线，不是经验失败频率。
raw/adhesion.npz 为未做材料标定的假设吸引曲线。

SCHEMA.json给出实际数组shape和dtype。CONTRACT.json声明兼容范围。
原v126终点评分接口已验证；NPZ是明确声明的诊断张量协议，未声称与所有真实运行器逐字节一致。
未生成不存在的optimizer、模型权重、native INT8或Isaac恢复记录。
derived/RESULT_LINKS.json逐图逐表指向保存字段/回合；SUMMARY.json保存复算统计。
RAW_HASHES.json为保存副本的SHA256；VALIDATION.json为本地复算；SERVER_SYNC.json为远端校验回执。

最新路径
论文 outputs/qawm-contact-paper-cvpr2026/main.pdf
附录 outputs/qawm-contact-paper-cvpr2026/supplementary.pdf
附录源码 sec/appendix_v13.tex，由sec/supplementary_content.tex引入
服务器 /root/qawm-supplement-v13-20261108
SSH ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com
服务器Python /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python

绘图沿用参考图：蓝/绿/酒红/橙线、加粗标记、浅色区域、蓝白红热图；柱体渐变透明、粗描边与黑色顶线。重建标记置于图注。
旧附录保存在previous_supplementary_content.tex；历史PTQ/PPO只作归档，不代替当前QAT证据。
