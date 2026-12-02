"""Render confirmed Task1 baselines and explicit unmeasured QAWM slots.

The supplied report excludes its obsolete QAWM/PTQ/PPO sections. Historical
CSVs and figures remain on disk, but this default plotting path never reads them.
"""
from __future__ import annotations
import csv, json, hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.font_manager import fontManager
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA,FIG,TABLES=ROOT/"data",ROOT/"figures",ROOT/"sec/results_tables"
for directory in [FIG,TABLES]:directory.mkdir(exist_ok=True)
for font in (ROOT/"fonts").glob("*.ttf"):fontManager.addfont(str(font))
plt.rcParams.update({"font.family":"Times New Roman","font.size":8.4,
 "axes.labelsize":8.4,"axes.titlesize":9.0,"xtick.labelsize":8.0,"ytick.labelsize":8.0,
 "legend.fontsize":7.5,"mathtext.fontset":"stix","axes.linewidth":.65,
 "axes.edgecolor":"#737373","axes.labelcolor":"#222222","text.color":"#202020",
 "xtick.color":"#333333","ytick.color":"#333333","pdf.fonttype":42,"ps.fonttype":42,
 "svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"})
GOLD,SAGE,BLUE,TEAL,PURPLE,INK="#F4CA45","#9FC18A","#587EAD","#7EAAA9","#8A75B7","#40566E"
EDGE="#4D5554"
LABEL={"smolvla":"SmolVLA","act":"ACT","pi0":r"$\pi_0$","pi05":r"$\pi_{0.5}$","dp":"DP (EMA)"}
COLOR={"smolvla":BLUE,"act":SAGE,"pi0":PURPLE,"pi05":GOLD,"dp":TEAL}
def read(name):
 with (DATA/name).open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
external=read("external_baselines.csv");index={r["id"]:r for r in external}
EXPECTED={"smolvla":(77,50,1,193.800,193.800,1.876),"act":(101,100,1,9.558,9.558,1.329),
 "pi0":(108,50,50,88.050,1.836,8.909),"pi05":(114,10,10,92.158,9.288,8.909),
 "dp":(93,16,8,1809.454,235.361,2.604)}
assert set(index)==set(EXPECTED)
for key,row in index.items():
 assert row["task_id"]=="T1" and int(row["episodes"])==128
 assert abs(100*int(row["successes"])/128-float(row["success_percent"]))<=.0051
 actual=(int(row["successes"]),int(row["prediction_steps"]),int(row["execution_steps"]),
  float(row["prediction_mean_ms"]),float(row["call_mean_ms"]),float(row["peak_memory_gib"]))
 assert actual==EXPECTED[key],(key,actual)
provenance=json.loads((DATA/"provenance.json").read_text(encoding="utf-8"))
assert hashlib.sha256((DATA/"task1_baseline_source_20261101.pdf").read_bytes()).hexdigest()==provenance["active_baseline_source"]["sha256"]
def style(ax):
 ax.set_axisbelow(True);ax.grid(axis="y",color="#E5E5E5",linewidth=.55)
 ax.spines[["top","right"]].set_visible(False);ax.tick_params(length=2.3,width=.55,pad=2.2)
def bars(ax,x,values,color,width=.58,labels=True,fmt=".2f",fontsize=7.4):
 result=ax.bar(x,values,width=width,color=color,edgecolor=EDGE,linewidth=.75,zorder=3)
 for rect,value in zip(result,values):
  rect.set_path_effects([pe.SimplePatchShadow(offset=(1.2,-1.2),alpha=.15,shadow_rgbFace=(.2,.2,.2)),pe.Normal()])
  if labels:ax.annotate(format(value,fmt),(rect.get_x()+rect.get_width()/2,value),xytext=(0,3),textcoords="offset points",ha="center",va="bottom",fontsize=fontsize,zorder=6)
 return result

def save(fig,name):
 for ext in ["pdf","svg","png"]:
  fig.savefig(FIG/(name+"."+ext),dpi=600,bbox_inches="tight",pad_inches=.035,
   metadata={"Creator":"QAWM-Contact verified-baseline plotting script"} if ext=="pdf" else None)
 plt.close(fig)

# Main-paper Figure3: five measured baselines; no numeric QAWM bar.
order=["smolvla","dp","act","pi0","pi05"];rows=[index[k] for k in order]
fig,ax=plt.subplots(figsize=(3.36,2.24));fig.subplots_adjust(left=.15,right=.995,bottom=.22,top=.96)
bars(ax,np.arange(5),[float(r["success_percent"]) for r in rows],[COLOR[k] for k in order],width=.63)
ax.set_xticks(np.arange(5),[LABEL[k] for k in order],rotation=22,ha="right",rotation_mode="anchor")
ax.set_ylim(0,105);ax.set_yticks([0,25,50,75,100]);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
ax.set_ylabel("Insertion success rate");style(ax);save(fig,"Figure3_task1_baselines")

# Supplement: fresh prediction and all-call means retain their distinct meanings.
order=["smolvla","act","pi0","pi05","dp"];rows=[index[k] for k in order];x=np.arange(5)
fig,axes=plt.subplots(1,2,figsize=(7.05,2.50),gridspec_kw={"width_ratios":[1.25,1]})
fig.subplots_adjust(left=.07,right=.99,bottom=.20,top=.86,wspace=.32)
ax=axes[0];fresh=[float(r["prediction_mean_ms"]) for r in rows];calls=[float(r["call_mean_ms"]) for r in rows]
bars(ax,x-.18,fresh,GOLD,width=.33,labels=False);bars(ax,x+.18,calls,SAGE,width=.33,labels=False)
ax.set_yscale("log");ax.set_ylim(.7,6500);ax.set_yticks([1,10,100,1000]);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
ax.set_xticks(x,[LABEL[k] for k in order]);ax.set_ylabel("Mean latency (ms, log scale)");ax.set_title("(a) Fresh prediction and all calls",fontweight="bold",pad=11)
style(ax);ax.legend([plt.Rectangle((0,0),1,1,facecolor=GOLD,edgecolor=EDGE),plt.Rectangle((0,0),1,1,facecolor=SAGE,edgecolor=EDGE)],
 ["Fresh prediction","All calls"],frameon=False,loc="upper left",ncol=2,columnspacing=1.1,handlelength=1.2)
for j,(pv,cv) in enumerate(zip(fresh,calls)):
 if abs(pv-cv)<.0005:ax.annotate(f"{pv:.1f}",(j,pv),xytext=(0,3),textcoords="offset points",ha="center",fontsize=6.9)
 else:
  for offset,value in [(-.18,pv),(.18,cv)]:ax.annotate(f"{value:.1f}",(j+offset,value),xytext=(0,3),textcoords="offset points",ha="center",fontsize=6.9)
ax=axes[1];bars(ax,x,[float(r["peak_memory_gib"]) for r in rows],[COLOR[k] for k in order],fmt=".3f")
ax.set_ylim(0,11);ax.set_yticks([0,2,4,6,8,10]);ax.set_xticks(x,[LABEL[k] for k in order]);ax.set_ylabel("Sampled peak GPU memory (GiB)")
ax.set_title("(b) Per-policy memory measurements",fontweight="bold",pad=11);style(ax);save(fig,"FigureS1_policy_resources")

def table(stem,columns,header,rows,caption,label,placement="t"):
 lines=[r"\begin{table}["+placement+"]",r"\centering",r"\caption{"+caption+"}",r"\label{"+label+"}",
  r"\small\setlength{\tabcolsep}{3.5pt}",r"\begin{tabular}{"+columns+"}",r"\toprule",header+r"\\",r"\midrule"]
 lines.extend(" & ".join(row)+r"\\" for row in rows)
 lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table}",""])
 (TABLES/(stem+".tex")).write_text("\n".join(lines),encoding="utf-8")
external_rows=[[LABEL[r["id"]],r["successes"]+"/"+r["episodes"],r["success_percent"],r["prediction_steps"]+"/"+r["execution_steps"]] for r in external]
ours=read("task1_qawm_results_pending.csv")
assert len(ours)==1 and ours[0]["status"]=="pending"
assert all(ours[0][k]=="" for k in ["successes","episodes","success_percent","prediction_mean_ms","call_mean_ms","peak_memory_gib"])
comparison=[row[:] for row in external_rows]+[[r"\midrule \qawm",r"\textemdash",r"\textemdash",r"\textemdash"]]
table("task1_current_comparison","lrrr",r"Policy & Successes & SR (\%) & Pred./exec.",comparison,
 r"Task~1 baseline measurements. Pred./exec. denotes actions generated per prediction and executed before a new observation. QAWM-Contact entries await evaluation.","tab:task1_comparison",placement="H")
table("external_success","lrrr",r"Policy & Successes & SR (\%) & Pred./exec.",external_rows,
 r"Task~1 insertion: frozen baseline checkpoints and their prediction/execution schedules, with 128 episodes per policy.","tab:external_success")
table("external_resources","lrrr",r"Policy & Fresh pred. & All calls & Peak GPU",[
 [LABEL[r["id"]],r["prediction_mean_ms"],r["call_mean_ms"],r["peak_memory_gib"]] for r in external],
 r"Task~1 baseline resource measurements. Fresh-prediction and all-call means are in ms; sampled peak GPU memory is in GiB. Timing scopes follow the corresponding implementations.","tab:external_resources")
task2=read("task2_results_pending.csv")
assert all(r["task_id"]=="T2" and r["status"]=="pending" for r in task2)
assert all(not any(r[k] for k in ["successes","episodes","success_percent","mean_ms","p95_ms"]) for r in task2)
table("task2_pending","lrrr",r"Method & Success (\%) & Mean & p95",[
 [LABEL.get(r["id"],r["label"]),r"\textemdash",r"\textemdash",r"\textemdash"] for r in task2],
 r"Task~2 pick-and-place: quantitative evaluation pending. Dashes reserve unmeasured entries. Latency is in ms per model call.","tab:task2_pending",placement="H")
verification=dict(source_pdf_sha256=provenance["active_baseline_source"]["sha256"],baseline_rows_verified=5,
 external_baseline_values_changed=False,old_QAWM_and_PPO_sections_used=False,QAWM_contact_result_status="pending",
 measured_figures=["Figure3_task1_baselines","FigureS1_policy_resources"],
 excluded_legacy_figures=["Figure3_precision_allocation","Figure4_policy_success"])
(DATA/"baseline_derived_statistics.json").write_text(json.dumps(verification,indent=2)+"\n",encoding="utf-8")
print(json.dumps(verification,indent=2))
