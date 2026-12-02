from pathlib import Path
import json

D=Path(__file__).resolve().parent
raw=json.loads((D/'PLOT_DATA.json').read_text(encoding='utf-8'))
metrics=['weighted_total','motion_COM','coordinate','visible_events','belief_consistency','reward']
data=dict(date=raw['date'],counts=raw['counts'],qat_count=raw['qat_count'],
    float={v:[{k:r[k] for k in ['H','phase_update','origin']+metrics} for r in rows] for v,rows in raw['float'].items()},qat=raw['qat'])
code=r'''import { H1,H2,LineChart,Select,Checkbox,useHostTheme,useState,type ChartSeries } from "cursor/canvas";
type Row={H:number;origin:string;[key:string]:number|string};
type Data={date:string;counts:Record<string,number>;qat_count:number;float:Record<string,Row[]>;qat:Row[]};
const DATA:Data=__DATA__;
const VS=["M0","A1","A2","A3"];
const NAMES:Record<string,string>={M0:"M0 · 完整主模型",A1:"A1 · 去 GRU 历史传递",A2:"A2 · 关系池化替代图消息传递",A3:"A3 · 关闭接触残差"};
const METRICS:Record<string,string>={weighted_total:"联合总损失（按实际权重重建）",motion_COM:"未来物体中心投影损失",coordinate:"当前视觉坐标损失",visible_events:"可见事件 / 附着弱监督损失",belief_consistency:"历史与想象信念一致性损失",reward:"回报预测损失",base_task:"QAT 共同任务损失（移除附加蒸馏 / 排序）",ranking:"QAT 候选轨迹排序损失"};
function mean(rows:Row[],key:string,n:number){return rows.map((r,i)=>{const a=rows.slice(Math.max(0,i-n+1),i+1).filter(x=>x.origin===r.origin);return a.reduce((s,x)=>s+Number(x[key]),0)/a.length;});}
export default function TrainingCurves(){
 const theme=useHostTheme();
 const [view,setView]=useState("main");const [variant,setVariant]=useState("M0");
 const [phase,setPhase]=useState("5");const [origin,setOrigin]=useState("repaired600");
 const [averaged,setAveraged]=useState(true);const [log,setLog]=useState(true);
 const hs=view==="qat"?[1,5,10]:[1,5,10].filter(h=>DATA.float["M0"].some(r=>r.H===h&&r.origin===origin));
 const h=hs.includes(Number(phase))?Number(phase):hs[0];
 const rows=(v:string)=>DATA.float[v].filter(r=>r.H===h&&r.origin===origin);
 const selected=rows(variant);const shared=Math.min(...VS.map(v=>rows(v).length));
 const qrows=DATA.qat.filter(r=>r.H===h);
 const note={fontSize:12,color:theme.text.secondary,lineHeight:1.7};
 const tx=(ys:number[])=>log?ys.map(x=>Math.log10(1+x)):ys;
 const chart=(metric:string)=>{
  let categories:string[]=[];let series:ChartSeries[]=[];let caption="";
  if(view==="main"){
   categories=selected.map(r=>String(r.phase_update));
   series=[{name:NAMES[variant]+" · 每次原始记录",data:tx(selected.map(r=>Number(r[metric]))),tone:"neutral"}];
   if(averaged)series.push({name:NAMES[variant]+" · 最近最多10次均值",data:tx(mean(selected,metric,10)),tone:"info"});
   caption=`共 ${selected.length} 次已提交更新；未跨越物理投影修复边界平滑。`;
  }else if(view==="comparison"){
   categories=rows("M0").slice(0,shared).map(r=>String(r.phase_update));
   series=VS.map(v=>{const a=rows(v).slice(0,shared);return {name:NAMES[v]+(averaged?" · 10次均值":" · 原始"),data:tx(averaged?mean(a,metric,10):a.map(r=>Number(r[metric])))};});
   caption=`比较当前来源四个模型共有的前 ${shared} 次更新。各模型的完整数据在“单模型”中显示。`;
  }else{
   categories=qrows.map(r=>String(r.update));
   const keys=metric==="ranking"?["contact_FP16","contact_W8A8"]:["ordinary_FP16","ordinary_W8A8","contact_FP16","contact_W8A8"];
   series=keys.map(k=>({name:k.replace("_"," / ")+(averaged?" · 同H5条均值":" · 原始"),data:tx(averaged?mean(qrows,k+"_"+metric,5):qrows.map(r=>Number(r[k+"_"+metric])))}));
   caption=`旧300更新M0教师，ordinary/contact 各178次成对更新；本H共 ${qrows.length} 条。FP16/W8A8共用更新，不是四次独立训练。`;
  }
  if(!categories.length)return null;
  return <section key={metric} style={{padding:"18px 0",minWidth:0,borderTop:"1px solid "+theme.stroke.secondary}}>
   <H2>{METRICS[metric]}</H2>
   <p style={note}>纵轴：{log?"log10(1 + 损失)，零值保留":"原始损失"}（无量纲）</p>
   <LineChart categories={categories} series={series} height={metric==="weighted_total"?320:270} beginAtZero/>
   <p style={{...note,textAlign:"center"}}>横轴：{view==="qat"?"累计成对优化器更新次数（仅显示当前 H）":`H${h} 阶段实际更新次数`}</p>
   <p style={note}>{caption}</p>
   <p style={note}>来源：{view==="qat"?"QAT-fixed10-v44/fit + continuation600-v175/qat-fit/training.jsonl":origin==="repaired600"?"rigid-position600-v182/runs/模型/H/training.jsonl":"fixed10-grasp-repaired-v2/runs/模型/H/training.jsonl"} · 快照 {DATA.date}（上海时间）</p>
  </section>;
 };
 const items=view==="qat"?["base_task","motion_COM","ranking"]:view==="comparison"?["motion_COM","coordinate","visible_events","belief_consistency"]:["weighted_total","motion_COM","coordinate","visible_events","belief_consistency","reward"];
 return <main style={{padding:24,maxWidth:1350,margin:"0 auto",background:theme.bg.editor,color:theme.text.primary,fontFamily:"system-ui, sans-serif"}}>
  <H1>QAWM-Contact · 当前训练曲线</H1>
  <p style={note}>快照 {DATA.date}（上海时间） · 同10条完整任务轨迹 · 只统计已提交的优化器更新</p>
  <div style={{display:"flex",flexWrap:"wrap",gap:28,padding:"12px 0 18px",borderBottom:"1px solid "+theme.stroke.primary}}>
   {VS.map(v=><div key={v}><div style={note}>{NAMES[v]}</div><strong style={{fontSize:20}}>{DATA.counts[v]} / 600</strong><div style={note}>H1 / H5 / H10：{[1,5,10].map(x=>DATA.float[v].filter(r=>r.H===x).length).join(" / ")}</div></div>)}
  </div>
  <p style={{...note,fontSize:14,color:theme.text.primary}}>主模型的运动预测损失仍有尖峰，H5修复后未呈持续下降趋势；事件损失较低并不能代替闭环验证。QAT当前可画的是旧教师各178次记录，新600教师QAT尚无训练曲线。</p>
  <div style={{display:"flex",alignItems:"center",flexWrap:"wrap",gap:14,padding:"14px 0"}}>
   <Select value={view} onChange={setView} options={[{value:"main",label:"单模型完整分项"},{value:"comparison",label:"主模型与消融对照"},{value:"qat",label:"旧教师 QAT 对照"}]}/>
   {view==="main"&&<Select value={variant} onChange={setVariant} options={VS.map(v=>({value:v,label:NAMES[v]}))}/>}
   {view!=="qat"&&<Select value={origin} onChange={setOrigin} options={[{value:"repaired600",label:"物理投影修复后：101–200"},{value:"base300",label:"原300更新父模型：1–100"}]}/>}
   <Select value={String(h)} onChange={setPhase} options={hs.map(x=>({value:String(x),label:`H${x} · 预测${x}步`}))}/>
   <Checkbox checked={averaged} onChange={setAveraged} label="叠加/显示滑动均值"/>
   <Checkbox checked={log} onChange={setLog} label="log10(1+损失)"/>
  </div>
  {view==="main"&&chart(items[0])}
  <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(380px,1fr))",gap:"0 28px"}}>{(view==="main"?items.slice(1):items).map(chart)}</div>
  <section style={{paddingTop:16,borderTop:"1px solid "+theme.stroke.primary}}>
   <H2>数据口径</H2>
   <p style={note}>每个H阶段目标200次。原父模型每H已有100次；当前修复分支补齐后100次。按来源分开展示，避免跨物理模型变更连线。修复后H10尚无日志，因此该来源不展示H10空图。此前预训练不计入这些更新数。</p>
   <p style={note}>损失是训练窗口的目标值，不是微米误差或成功率。当前没有独立验证损失曲线。各模型有效窗口可能不同，消融效果需要统一条件下的独立闭环比较。</p>
   <p style={note}>ordinary没有排序项；contact共同任务损失已去掉额外蒸馏和排序项。W8A8为假量化训练，不能据此推断整数部署速度。A3仍保留学习接触门控。</p>
   <p style={note}>快照与22个源日志哈希：training-curves-v198/CURVES_SNAPSHOT.json；训练及评测继续运行。</p>
  </section>
 </main>;
}
'''
target=Path('C:/Users/吴家豪/.cursor/projects/c-Users-Documents/canvases/QAWM-training-latest.canvas.tsx')
target.write_text(code.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
print(str(target),target.stat().st_size)
