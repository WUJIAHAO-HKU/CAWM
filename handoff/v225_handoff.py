"""Latest video and manuscript paths shared by the Word and ZIP builders."""
from pathlib import Path
import json
import shutil


def entries(handoff):
    paper = handoff.resolve().parent / "qawm-contact-paper-cvpr2026"
    take = paper / "round11" / "edge-placement-v225"
    scripts = ["pipeline.sh", "capture.py", "encode.py", "belief.py", "design.py",
               "m0_forecast.py", "search.cpp", "qat_belief.py", "qat_probe.py", "film.py"]
    videos = ["native-r1/full_dual_rgb.mp4", "01_contact_graph.mp4",
              "02_candidate_futures.mp4", "03_QAT_precision_atlas.mp4"]
    papers = ["main.pdf", "main.tex", "supplementary.pdf", "supplementary.tex"]
    for root, names in [(take, scripts + videos + ["three_videos_v225.zip"]),
                        (paper, papers)]:
        for name in names:
            assert (root / name).is_file(), root / name
    return dict(directory=str(take), recording_sources={n: str(take/n) for n in scripts},
                outputs=[str(take/n) for n in videos], paper={n: str(paper/n) for n in papers},
                archive=str(take/"three_videos_v225.zip"), remote_directory="/root/blockdata/qawm-video-v225")


def add_section(doc, handoff):
    from docx.shared import Pt
    data = entries(handoff)
    head = doc.add_heading("v225 抓放录像与当前论文路径", 1)
    head.paragraph_format.page_break_before = True
    def line(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.add_run(text).font.size = Pt(10)
    doc.add_heading("录制代码与视频", 2)
    line("以下文件均位于本机目录")
    line(Path(data["directory"]).as_posix())
    line("英博云运行目录为 " + data["remote_directory"] + "。pipeline.sh 串联录制、离线推演与视频导出。")
    line("capture.py 驱动 Isaac 并记录双 RGB。encode.py 导出原速录像，design.py 绘制接触图与候选轨迹，film.py 绘制 QAT 热图。")
    for title, path in zip(["原速双 RGB", "GRU 历史信念与接触图", "候选轨迹与世界模型预测", "QAT 精度误差与预算示意"], data["outputs"]):
        line(title + "　" + Path(path).relative_to(data["directory"]).as_posix())
    line("录像采用脚本执行，模型预测按该轨迹离线计算。三个可视化与原速录像一起收录在交接包的 video_materials/v225/three_videos_v225.zip。")
    doc.add_heading("论文正文和附录", 2)
    line("本机论文工作目录")
    line(Path(data["paper"]["main.pdf"]).parent.as_posix())
    line("正文为 main.pdf，LaTeX 入口为 main.tex。附录为 supplementary.pdf，入口为 supplementary.tex。交接包的 paper_snapshot 目录保存两份 PDF 副本。")


def sync(handoff):
    data = entries(handoff)
    directory = handoff/"video_materials"
    idx = directory/"VIDEO_PATH_INDEX.json"
    j = json.loads(idx.read_text(encoding="utf-8"))
    j["v225_inside_target_edge_pickplace"].update(data)
    idx.write_text(json.dumps(j, ensure_ascii=False, indent=2), encoding="utf-8")
    p = handoff/"paths.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    j["latest_video_recording"] = data
    p.write_text(json.dumps(j, ensure_ascii=False, indent=2), encoding="utf-8")
    dest = directory/"v225"
    dest.mkdir(exist_ok=True)
    for name in ("pipeline.sh", "encode.py", "capture.py", "three_videos_v225.zip"):
        shutil.copy2(Path(data["directory"])/name, dest/name)
