from pathlib import Path
import json

d=Path(__file__).resolve().parent
raw=json.loads((d/'PLOT_DATA.json').read_text(encoding='utf-8'))
metrics=['weighted_total','motion_COM','coordinate','visible_events','belief_consistency','reward']
data={'date':raw['date'],'counts':raw['counts'],'qat_count':raw['qat_count'],
      'float':{v:[{k:r[k] for k in ['H','phase_update','origin']+metrics} for r in rows] for v,rows in raw['float'].items()},
      'qat':raw['qat']}
code=r'''import { H1, H2, LineChart, Select, Checkbox, useHostTheme, useState, type ChartSeries } from "cursor/canvas";
type Row = { H:number; origin:string; [key:string]:number|string };
type Data = {date:string; counts:Record<string,number>; qat_count:number; float:Record<string,Row[]>; qat:Row[]};
const DATA:Data = __DATA__;
const VARIANTS=["M0","A1","A2","A3"];
const NAMES:Record<string,string>={M0:"M0 · 完整主模型",A1:"A1 · 无 GRU 历史传递",A2:"A2 · 关系池化替代消息传递",A3:"A3 · 关闭接触残差"};
const METRICS:Record<string,string>={weighted_total:"联合总损失（按实际权重重建）",motion_COM:"未来物体中心投影损失",coordinate:"当前视觉坐标损失",visible_events:"可见事件 / 附着弱监督损失",belief_consistency:"历史与想象信念一致性损失",reward:"回报预测损失",base_task:"共同任务损失（去除附加蒸馏 / 排序）",ranking:"候选轨迹排序损失"};
const TONES:ChartSeries["tone"][]=["warning","info","success","neutral"];
const smooth=(rows:Row[],key:string,n:number)=>rows.map((r,i)=>{
  const recent=rows.slice(Math.max(0,i-n+1),i+1).filter(x=>x.origin===r.origin);
  return recent.reduce((s,x)=>s+Number(x[key]),0)/recent.length;
});
export default function TrainingComparison(){
  const theme=useHostTheme();
  const [view,setView]=useState("individual");
  const [variant,setVariant]=useState("M0");
  const [phase,setPhase]=useState("1");
  const [log,setLog]=useState(true);
  const [averaged,setAveraged]=useState(false);
  const h=Number(phase);
  const byH=(rows:Row[])=>rows.filter(r=>r.H===h);
  const note={fontSize:12,color:theme.text.secondary,lineHeight:1.7};
  const tx=(xs:number[])=>log?xs.map(x=>Math.log10(1+x)):xs;
  const selected=byH(DATA.float[variant]);
  const shared=Math.min(...VARIANTS.map(v=>byH(DATA.float[v]).length));
  const qRows=byH(DATA.qat);
  const chart=(metric:string)=>{
    let categories:string[]=[];
    let series:ChartSeries[]=[];
    let caption="";
    if(view==="individual"){
      categories=selected.map(r=>String(r.phase_update));
      series=[{name:NAMES[variant]+" · 原始损失",data:tx(selected.map(r=>Number(r[metric]))),tone:"neutral"},
        {name:NAMES[variant]+" · 最近10次均值",data:tx(smooth(selected,metric,10)),tone:"info"}];
      caption=`全部 ${selected.length} 次有效更新；最近10次均值在阶段内第100次后的续训边界重置。`;
    }else if(view==="comparison"){
      categories=Array.from({length:shared},(_,i)=>String(i+1));
      series=VARIANTS.map((v,i)=>{
        const rows=byH(DATA.float[v]).slice(0,shared);
        return {name:NAMES[v]+(averaged?" · 10次均值":" · 原始"),data:tx(averaged?smooth(rows,metric,10):rows.map(r=>Number(r[metric]))),tone:TONES[i]};
      });
      caption=`仅比较四个模型都已记录的前 ${shared} 次更新；超出公共长度的记录在“单模型全曲线”中显示，未补零或外推。`;
    }else{
      categories=qRows.map(r=>String(r.update));
      const keys=metric==="ranking"?["contact_FP16","contact_W8A8"]:["ordinary_FP16","ordinary_W8A8","contact_FP16","contact_W8A8"];
      series=keys.map((k,i)=>({name:k.replace("_"," / ")+(averaged?" · 同H5条均值":" · 原始"),data:tx(averaged?smooth(qRows,k+"_"+metric,5):qRows.map(r=>Number(r[k+"_"+metric]))),tone:TONES[i]}));
      caption=`H${h} 共 ${qRows.length} 条记录。两套配方共用同批样本、固定300次更新的M0教师；同一更新覆盖FP16和W8A8。`;
    }
    return <section key={metric} style={{minWidth:0,padding:"18px 0",borderTop:"1px solid "+theme.stroke.secondary}}>
      <H2>{METRICS[metric]}</H2>
      <p style={note}>纵轴：{log?"log10(1 + 损失)，保留零值":"原始损失"} · 无量纲</p>
      <LineChart height={view==="individual"&&metric==="weighted_total"?320:260} categories={categories} series={series} beginAtZero={true}/>
      <div style={{...note,textAlign:"center"}}>横轴：{view==="qat"?"累计成对优化器更新次数（只显示当前 H）":`H${h} 阶段有效更新次数`}</div>
      <p style={note}>{caption}</p>
      <p style={note}>来源：{view==="qat"?"QAT-fixed10-v44/fit 与 continuation600-v175/qat-fit/training.jsonl":"fixed10-grasp-repaired-v2 与 continuation600-v175 / runs / 模型 / H / training.jsonl"} · 快照 {DATA.date}（上海时间）</p>
    </section>;
  };
  const items=view==="qat"?["base_task","motion_COM","ranking"]:view==="comparison"?["motion_COM","coordinate","visible_events","belief_consistency"]:["weighted_total","motion_COM","coordinate","visible_events","belief_consistency","reward"];
  return <main style={{padding:24,maxWidth:1360,margin:"0 auto",color:theme.text.primary,background:theme.bg.editor,fontFamily:"system-ui, sans-serif"}}>
    <H1>QAWM-Contact · 主模型、消融与 QAT 训练曲线</H1>
    <p style={note}>真实日志快照 {DATA.date}（上海时间） · 仅包含已提交的优化器更新 · 同10条完整任务轨迹</p>
    <div style={{display:"flex",gap:28,flexWrap:"wrap",padding:"12px 0 18px",borderBottom:"1px solid "+theme.stroke.primary}}>
      {VARIANTS.map(v=><div key={v}><div style={note}>{NAMES[v]}</div><strong style={{fontSize:20}}>{DATA.counts[v]} / 600</strong><div style={note}>H1 / H5 / H10：{[1,5,10].map(x=>DATA.float[v].filter(r=>r.H===x).length).join(" / ")}</div></div>)}
      <div><div style={note}>QAT · ordinary / contact</div><strong style={{fontSize:20}}>各 {DATA.qat_count} / 600</strong><div style={note}>FP16 + W8A8 成对更新</div></div>
    </div>
    <p style={{...note,fontSize:14,color:theme.text.primary}}>当前主要信号：M0 续训的运动预测损失出现大尖峰，当前视觉坐标损失相对平稳；H10 仍有明显波动。QAT 两套配方尚未显示稳定的共同任务损失下降。图中保留原始值，没有裁剪异常点。</p>
    <div style={{display:"flex",gap:18,flexWrap:"wrap",alignItems:"center",padding:"12px 0"}}>
      <Select value={view} onChange={setView} options={[{value:"individual",label:"单模型全曲线"},{value:"comparison",label:"主模型 / 消融对照"},{value:"qat",label:"QAT 配方 / 精度对照"}]}/>
      {view==="individual"&&<Select value={variant} onChange={setVariant} options={VARIANTS.map(v=>({value:v,label:NAMES[v]}))}/>}
      <Select value={phase} onChange={setPhase} options={[{value:"1",label:"H1 · 预测1步"},{value:"5",label:"H5 · 预测5步"},{value:"10",label:"H10 · 预测10步"}]}/>
      <Checkbox checked={log} onChange={setLog} label="对数显示 log10(1+损失)"/>
      {view!=="individual"&&<Checkbox checked={averaged} onChange={setAveraged} label="显示滑动均值（默认原始值）"/>}
    </div>
    {view==="individual"&&chart(items[0])}
    <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(380px,1fr))",gap:"0 28px"}}>{(view==="individual"?items.slice(1):items).map(chart)}</div>
    <section style={{paddingTop:18,borderTop:"1px solid "+theme.stroke.primary}}>
      <H2>读图说明</H2>
      <p style={note}>H1 / H5 / H10 表示预测未来1 / 5 / 10步，每个阶段目标200次更新。横轴只累计该阶段的有效更新，中间可能穿插其他阶段；不等于墙钟时间。显示的更新数不含此前预训练。</p>
      <p style={note}>联合总损失由15项日志分量乘实际权重重建。QAT的共同任务损失移除了contact配方额外的蒸馏与排序项；ordinary没有排序项，不填充虚构零值。曲线先在原始空间求算术均值，再做显示变换。</p>
      <p style={note}>不同模型的有效采样窗口可能不同，训练损失低不等于独立测试成功率高。这里没有独立验证损失曲线，损失数值也不是微米误差。A3仍保留学习接触门控；W8A8曲线来自假量化训练，不表示整数部署速度。</p>
      <p style={note}>完整源记录及校验哈希：round11/training-curves-v179/CURVES_SNAPSHOT.json。所有图表使用同一固定快照，训练进程继续运行。</p>
    </section>
  </main>;
}
'''
target=Path('C:/Users/吴家豪/.cursor/projects/c-Users-Documents/canvases/QAWM-training-comparison.canvas.tsx')
target.write_text(code.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
print(str(target),target.stat().st_size)
