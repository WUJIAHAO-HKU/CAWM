"""Render explicitly red historical QAWM placeholders beside confirmed Task1 baselines.

Legacy QAWM data are archived prototype measurements, not current model results.
This script never edits the confirmed baseline CSV or pending formal results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.text import Text
RED="#C43B3B"
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
TABLES = ROOT / "sec" / "results_tables"
TABLES.mkdir(exist_ok=True)
for file in (ROOT / "fonts").glob("*.ttf"):
    fontManager.addfont(str(file))
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8.4,
    "axes.labelsize": 8.4, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6, "mathtext.fontset": "stix",
    "axes.linewidth": .65, "axes.edgecolor": "#737373",
    "axes.labelcolor": "#222222", "text.color": "#202020",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "hatch.linewidth": .5,
})
GOLD, SAGE, BLUE = "#FFBE85", "#94CE94", "#70A8CF"
TEAL, PURPLE, INK = "#A4C7E0", "#C8B2DD", "#487BAF"
EDGE = "#4D5554"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


fixed = read("fixed_configurations.csv")
selectors = read("selectors.csv")
external = read("external_baselines.csv")
fx = {r["id"]: r for r in fixed}
sx = {r["id"]: r for r in selectors}
ex = {r["id"]: r for r in external}
for row in fixed + selectors + external:
    assert row["task_id"] == "T1", "Reported numerical results belong to Task 1 insertion."
    if row.get("aggregation") != "reported run mean":
        assert abs(100 * int(row["successes"]) / int(row["episodes"])
                   - float(row["success_percent"])) <= .0051, row


def style(ax, grid="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#E5E5E5", linewidth=.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.3, width=.55, pad=2.2)


def bars(ax, x, values, color, width=.35, labels=True, inside=False, fmt=".2f"):
    rects = ax.bar(x, values, width=width, color=color, edgecolor=EDGE,
                   linewidth=.75, zorder=3)
    for rect, value in zip(rects, values):
        rect.set_path_effects([
            pe.SimplePatchShadow(offset=(1.45, -1.45), alpha=.16,
                                 shadow_rgbFace=(.2, .2, .2)), pe.Normal()
        ])
        if labels:
            ax.annotate(format(value, fmt),
                        (rect.get_x() + rect.get_width()/2, value),
                        xytext=(0, -9 if inside else 3),
                        textcoords="offset points", ha="center",
                        va="top" if inside else "bottom", fontsize=7.3,
                        zorder=6)
    return rects


def save(fig, stem):
    fig.canvas.draw()
    if stem=="Figure_task1_policy_comparison_placeholder":
        last=fig.axes[0].patches[-1]
        last.set_facecolor("#DFD3E9");last.set_edgecolor("#565266");last.set_hatch("///")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=600,
                    bbox_inches="tight", pad_inches=.035,
                    metadata={"Creator": "Historical QAWM placeholders from archived CSVs"}
                    if ext == "pdf" else None)
    plt.close(fig)


# Figure 3: Task 1 insertion, fixed precision/search and selector trade-offs.
fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.30),
                         gridspec_kw={"width_ratios": [1, 1, 1.12]})
fig.subplots_adjust(wspace=.40, left=.065, right=.993, bottom=.20, top=.82)
x = np.arange(3)
lo = [fx[f"{p}_low"] for p in ("fp32", "fp16", "int8")]
hi = [fx[f"{p}_high"] for p in ("fp32", "fp16", "int8")]
a = axes[0]
bars(a, x-.19, [float(r["success_percent"]) for r in lo], GOLD, fmt=".1f")
bars(a, x+.19, [float(r["success_percent"]) for r in hi], SAGE, fmt=".1f")
a.set_xticks(x, ["FP32", "FP16", "INT8"])
a.set_ylim(0, 105)
a.set_yticks([0, 25, 50, 75, 100])
a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
a.set_ylabel("Success rate")
a.set_title("(a) Fixed configurations", fontweight="bold", pad=20)
style(a)
a.legend([plt.Rectangle((0,0),1,1,facecolor=GOLD,edgecolor=EDGE),
          plt.Rectangle((0,0),1,1,facecolor=SAGE,edgecolor=EDGE)],
         ["Low", "High"], loc="upper center", ncol=2,
         bbox_to_anchor=(.48, 1.16), frameon=False,
         handlelength=1.3, columnspacing=1.1)

a = axes[1]
for offset, rows, color in [(-.19, lo, GOLD), (.19, hi, SAGE)]:
    means = [float(r["mean_ms"]) for r in rows]
    tails = [float(r["p95_ms"]) for r in rows]
    bars(a, x+offset, means, color, inside=True)
    a.vlines(x+offset, means, tails, colors=EDGE, linewidth=.65, zorder=4)
    a.scatter(x+offset, tails, marker="D", s=11, color=INK, linewidths=0,
              zorder=5)
a.set_xticks(x, ["FP32", "FP16", "INT8"])
a.set_ylim(0, 54)
a.set_yticks([0, 10, 20, 30, 40, 50])
a.set_ylabel("Model-call latency (ms)")
a.set_title("(b) Mean and p95 latency", fontweight="bold", pad=20)
style(a)
a.legend([Line2D([],[],marker="D",color=INK,linestyle="None",markersize=3.8)],
         ["p95"], loc="upper center", bbox_to_anchor=(.5,1.16), frameon=False)

a = axes[2]
colors = {"budget":SAGE,"precision":BLUE,"joint":GOLD,"random":TEAL}
for key in ("budget", "precision", "joint", "random"):
    row = sx[key]
    a.scatter(float(row["mean_ms"]), float(row["success_percent"]),
              s=64 if key=="joint" else 45,
              color=colors[key], edgecolor=EDGE, linewidth=.7,
              marker="s" if key=="random" else "o", zorder=5)
positions = {
    "joint": ((-4,-13),"center","Joint"),
    "budget": ((8,4),"left","Budget"),
    "precision": ((-2,-13),"center","Precision"),
    "random": ((0,-13),"center","Random"),
}
for key,(offset,align,label) in positions.items():
    row=sx[key]
    a.annotate(label, (float(row["mean_ms"]),float(row["success_percent"])),
               xytext=offset,textcoords="offset points",ha=align,fontsize=7.9)
joint, budget = sx["joint"], sx["budget"]
reduction = 100*(1-float(joint["mean_ms"])/float(budget["mean_ms"]))
a.annotate("", xy=(25.24,83.0),xytext=(30.55,83.0),
           arrowprops=dict(arrowstyle="->",color=INK,lw=.9))
a.text(27.8,83.45,f"{reduction:.1f}% less time",ha="center",fontsize=7.6,color=INK)
a.text(22.8,81.65,"81.25%",fontsize=7.0,color="#555555")
a.set_xlim(22,42)
a.set_ylim(75.2,85)
a.set_xticks([25,30,35,40])
a.set_yticks([76,78,80,82,84])
a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
a.set_xlabel("Mean model-call latency (ms)")
a.set_ylabel("Success rate",labelpad=1)
a.set_title("(c) Adaptive configuration",fontweight="bold",pad=20)
style(a,grid="both")
save(fig,"Figure_legacy_precision_placeholder")


# Figure 4: Task 1 insertion success, without an across-policy speed ranking.
order=["smolvla","dp","act","pi0","pi05"]
rows=[ex[k] for k in order]+[fx["native_fp32_high"]]
names=["SmolVLA","DP (EMA)","ACT",r"$\pi_0$",r"$\pi_{0.5}$","QAWM\nlegacy"]
fig,a=plt.subplots(figsize=(3.36,2.22))
fig.subplots_adjust(left=.15,right=.995,bottom=.28,top=.96)
bars(a,np.arange(6),[float(r["success_percent"]) for r in rows],
     [BLUE,TEAL,SAGE,PURPLE,INK,GOLD],width=.66)
a.set_xticks(np.arange(6),names,rotation=31,ha="right",rotation_mode="anchor")
a.set_ylim(0,105)
a.set_yticks([0,25,50,75,100])
a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
a.set_ylabel("Success rate")
style(a)
save(fig,"Figure_task1_policy_comparison_placeholder")

# The updated full QAWM-Contact stays unmeasured. Only the legacy row is red.
rows=[]
for key in ["smolvla","act","pi0","pi05","dp"]:
    row=ex[key]
    label={"smolvla":"SmolVLA","act":"ACT","pi0":r"$\pi_0$","pi05":r"$\pi_{0.5}$","dp":"DP (EMA)"}[key]
    rows.append(f"{label} & {row['successes']}/128 & {row['success_percent']} & {row['prediction_steps']}/{row['execution_steps']}"+r"\\")
legacy=fx['native_fp32_high']
rows.append(r"\textcolor{placeholderred}{QAWM (legacy)} & \textcolor{placeholderred}{111/128} & \textcolor{placeholderred}{86.72} & \textcolor{placeholderred}{3/1}\\")
rows.append(r"\qawm & \textemdash & \textemdash & \textemdash\\")
table=r"""\begin{table}[H]
\centering
\caption{Task~1 policy comparison. Pred./exec. gives actions predicted and executed before replanning. \textcolor{placeholderred}{The red legacy QAWM row is a historical placeholder.} The updated QAWM-Contact row awaits evaluation.}
\label{tab:task1_comparison}
\small\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrr}
\toprule
Policy & Successes & SR (\%) & Pred./exec.\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table}
"""
(TABLES/'task1_comparison_with_legacy.tex').write_text(table,encoding='utf-8')

def legacy_table(stem,caption,label,values):
    lines=[r'\begin{table}[H]',r'\color{placeholderred}',r'\centering',r'\caption{\color{placeholderred}'+caption+'}',r'\label{'+label+'}',r'\small\setlength{\tabcolsep}{3.5pt}',r'\begin{tabular}{lrrr}',r'\toprule',r'Configuration & SR (\%, $n$) & Mean & p95\\',r'\midrule']
    for row in values:
        lines.append(f"{row['label']} & {row['success_percent']} ({row['successes']}) & {float(row['mean_ms']):.2f} & {float(row['p95_ms']):.2f}"+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (TABLES/stem).write_text('\n'.join(lines)+'\n',encoding='utf-8')
legacy_table('legacy_fixed_placeholder.tex','Historical Task~1 QAWM configuration placeholders. Latency is in ms per model call; $n$ is successes out of128 episodes. The first six rows use TensorRT.','tab:fixed_results',fixed)
legacy_table('legacy_selectors_placeholder.tex','Historical Task~1 PPO selector placeholders. Latency is in ms per model call. Random budget is the reported run mean; PPO rows use the displayed checkpoint.','tab:selector_results',selectors)
reduction=100*(1-float(sx['joint']['mean_ms'])/float(sx['budget']['mean_ms']))
(DATA/'legacy_placeholder_statistics.json').write_text(json.dumps(dict(scope='User-authorized red historical QAWM placeholders only; updated QAWM-Contact remains pending',Task='T1',legacy_native_success_percent=float(legacy['success_percent']),joint_budget_mean_reduction_percent=reduction,confirmed_baselines_unchanged=True),indent=2)+'\n',encoding='utf-8')
print('Rendered red legacy placeholders; baseline CSV untouched; updated QAWM-Contact remains pending.')
