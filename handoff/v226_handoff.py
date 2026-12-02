from pathlib import Path
import json
import shutil

REMOTE = "/root/blockdata/qawm-task2-vdw-eval-v226"

def add_section(doc):
    head = doc.add_heading("Task2 持续黏附基线评测入口", 1)
    head.paragraph_format.page_break_before = True
    p = doc.add_paragraph
    doc.add_heading("英博云服务器与运行命令", 2)
    p("Windows 登录　ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com")
    p("登录后执行　cd " + REMOTE)
    p('POLICY=/absolute/path/to/your_policy.py\nbash launch.sh --development --seed 2026112101 --policy "$POLICY" --output "$PWD/runs/dev-$(date +%s)"')
    p("正式评测去掉 --development，选用 2026114601 至 2026114632 中的种子，每次指定新的输出目录。")
    doc.add_heading("接入策略与评分", 2)
    p("策略文件导出 make_policy()。对象实现 reset(seed) 和 act(obs)，返回五维归一化动作及日志字典。动作依次为 x、y、z、yaw 和对称开度速度。双 RGB 顺序为固定相机、腕部相机。")
    p("评分沿用 300 步上限、公开观测触发撤离后 1 秒稳定观察、目标中心 10 µm 容差。结果保存在本次运行目录的 episode.json。")
    doc.add_heading("黏附模型与验证", 2)
    p("v226 把 v225 的距离衰减求解器接到策略动作上。右垫张开时，独立物理探针测得右垫移动 7.020 µm，方块中心同向移动 7.019 µm。夹具材料与力–距离参数尚未经实物测量标定。")
    p("开发种子 2026112101 的接口测试跑满 300 个控制步，完成 3600 次求解器调用和 301 次相机检查，按超时结束。验收记录见 QUALIFICATION.json。基线成功率需用同学自己的策略权重测量。")
    p("旧 task2-baseline-sticky-v1 使用可拉伸连接；qawm-video-v225 用于录制脚本演示。基线策略统一使用本页 v226 入口。详细说明与可复核源码见交接包 task2_baseline_v226/HANDOFF_zh.md。")

def sync(handoff):
    src=handoff.parent/"qawm-contact-paper-cvpr2026/round11/task2-baseline-vdw-v226"
    dest=handoff/"task2_baseline_v226"
    dest.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f,dest/f.name)
    name=handoff/"paths.json"
    data=json.loads(name.read_text(encoding="utf-8"))
    data["task2_baseline_vdw"]={"host":"ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com","remote":REMOTE,
        "entry":"launch.sh","local":str(src),"guide":"task2_baseline_v226/HANDOFF_zh.md"}
    name.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
