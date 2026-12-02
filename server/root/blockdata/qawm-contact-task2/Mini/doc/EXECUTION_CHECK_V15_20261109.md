

## v15 2026-11-09 native execution check

QAWM v15 原生执行核验包
本包包含明确标记的真实权重、真实场景执行检查及失败记录。新回合不绑定此前设计成功率。
Task1 两次新建原生场景回放各12000步，状态与力逐列一致；稳定速度和角速度判据失败。
Task2 完整模型已加载，学习式分配器选择W8A8/H10/K16；首步geometry_valid=false，执行0步。
独立QAT探针执行35次CUDA INT8矩阵乘法，保存原始整数操作数和输出，逐元素复算一致。
3,202点检查确认新Task1与Task2 C++函数使用同一距离衰减近似力律。没有材料实测标定。

服务器目录：/root/qawm-execution-repair-v15-20261108
连接：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
cd至上述目录后：
  python verify_execution.py --allow-incomplete  # 结构和已有计算复算
  python verify_execution.py                     # 完整链门槛，当前应返回1
  python task1_native_replay.py --output task1-new --compare task1-r1
  python native_chain.py --output task2-new --controls 300
Task1新场景是圆形包络几何、脚本插入、原生动态释放；不是历史Task1环境和学习策略的复现。
Task2保留完整模型与有效性检查，不绕过感知门槛。算子探针不计作闭环规划内核调用。
task1-r*/native_trace.npz的state列顺序和SI换算在各manifest.json，commands为夹指目标位姿。
task2-r5/policy-000-failed.pt.gz保存允许输入、随机状态、后验、分配器及异常，不存在虚构动作。
native_qat_operands.npz保存x/y为INT8、z为INT32；NATIVE_QAT_PROBE.json列出每个算子。

完整链尚未通过：Task2无执行动作和任务终点；旧设计汇总没有逐回合因果执行绑定。
最新版论文及交接文档在paper/和QAWM_Contact_Project_Handoff.docx；已有归档保持不变。
论文数据修订：排序反转率采用v13张量5.93%到0.98%；不同来源延时不再解释为共同速度收益。

