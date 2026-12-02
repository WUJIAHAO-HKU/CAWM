# QAWM Contact 正方体分支交接入口

完整交接文档：[模型与微米正方体场景交接](../doc/QAWM_CONTACT_CUBE_HANDOVER_20261029.md)。

飞书版：https://bcn04ofa7f7w.feishu.cn/wiki/OIVWweGi1iPe6uk0vQecBavynYg

核查日期：2026-10-29 Asia/Shanghai。当前原生模型在 native_model/，833,173 参数，optimizer_steps=0，尚未训练或进行学习策略闭环评测；场景录像属于固定动作诊断。旧球体分支的训练入口不能直接当作原生正方体训练器。

CPU 与权重核查：[审计 JSON](../doc/QAWM_CONTACT_CUBE_HANDOVER_AUDIT_20261029.json)。当前结果为 74 passed、1 failed，失败项为旧黏附元数据断言。初始化清单中的模型源码哈希匹配，场景源码/配置已漂移；详情和下一阶段运行步骤见完整交接文档。
