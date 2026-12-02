双任务合成设计表
全部新增数字是明确假设，不是拟合真实分布。
表格仅保留SR一列，全部行标红为合成设计；Task1五个基线SR数值锚定data/external_baselines.csv原有值。
episodes.csv共1792个合成回合、14组；summary.csv逐组复算。Task2新增NVIDIA GR00T与LingBot-VLA 2.0设计行，未绑定实际checkpoint。
终点误差统计全部回合；任务耗时为模拟秒，失败按超时计。已有Task2六组逐回合记录完整保留在previous_task2_episodes.csv。
Task1设计增加释放撤离和稳定判据，与原AutoMate实测SR不能混同。
Task2完整模型的128个终点误差和成功标记保持Figure6原数据；新合成时刻不是旧视频或v10轨迹计时。
失败先分类从未进入目标区域，再分类到达但未脱黏撤离，其余为到达后的其他失败。两列不必合计100%。
失败条件占比不等于总失败率：主模型失败少，其某类失败占比仍可较高。
复算：C:/Anaconda/python.exe scripts/build_two_task_design.py（在论文目录）。
