"""Render actual committed M0 losses; preserve chronology, raw points and hashes."""
from pathlib import Path
import hashlib
import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PHASES = ['H1', 'H5', 'H10']
COLORS = {'H1': '#567BA8', 'H5': '#76A38D', 'H10': '#D2A23C'}
METRICS = [
    ('weighted_total', '联合训练总损失（按权重重建）'),
    ('motion_COM', '未来物体中心投影预测损失'),
    ('coordinate', '当前视觉关键点坐标损失'),
    ('belief_consistency', '想象信念与未来观测信念一致性损失'),
    ('visible_events', '可见事件与附着弱监督损失'),
    ('reward', '回报预测损失'),
]
KEY_TITLES = dict(METRICS)


def trailing_mean(values, window=10):
    values = np.asarray(values, dtype=float)
    return np.array([values[max(0, i-window+1):i+1].mean() for i in range(len(values))])


def build_data():
    source = json.loads((HERE/'COMMITTED_TRAINING_RECORDS.json').read_text(encoding='utf-8'))
    protocols = json.loads((HERE/'TRAINING_PROTOCOLS.json').read_text(encoding='utf-8'))
    receipts = json.loads((HERE/'SOURCE_RECEIPTS.json').read_text(encoding='utf-8'))
    for receipt in receipts:
        assert hashlib.sha256((HERE/receipt['local_file']).read_bytes()).hexdigest() == receipt['sha256']
        assert receipt['sha256'] == source['phases'][receipt['phase']]['source_sha256']
    all_rows = []
    summary = {}
    phase_rows = {}
    for phase in PHASES:
        protocol = protocols[phase]['protocol']
        assert protocol['effective_batch'] == protocol['physical_microbatch'] == 4
        rows = source['phases'][phase]['committed_records']
        assert len(rows) == 100
        assert [r['phase_updates_after'] for r in rows] == list(range(1, 101))
        compact = []
        for row in rows:
            assert row['effective_batch_pending'] == 0
            weights = dict(protocol['loss_weights'])
            weights['raw_neural_CAD_nonpenetration'] = row['geometry_weight']
            assert set(row['terms']) == set(weights)
            total = sum(weights[key]*value for key, value in row['terms'].items())
            values = {'weighted_total': total, **row['terms']}
            assert all(math.isfinite(x) for x in values.values())
            item = {'phase': phase, 'phase_update': row['phase_updates_after'],
                    'global_update': row['total_optimizer_steps'], **values}
            compact.append(item)
            all_rows.append(item)
        phase_rows[phase] = compact
        summary[phase] = {
            metric: {
                'first20_mean': float(np.mean([r[metric] for r in compact[:20]])),
                'last20_mean': float(np.mean([r[metric] for r in compact[-20:]])),
                'first20_median': float(np.median([r[metric] for r in compact[:20]])),
                'last20_median': float(np.median([r[metric] for r in compact[-20:]])),
            } for metric, _ in METRICS
        }
    all_rows.sort(key=lambda r: r['global_update'])
    assert [r['global_update'] for r in all_rows] == list(range(5369, 5669))
    segments = []
    for i, row in enumerate(all_rows, 1):
        row['new_update'] = i
        if not segments or segments[-1]['phase'] != row['phase']:
            segments.append({'phase': row['phase'], 'start': i, 'end': i})
        else:
            segments[-1]['end'] = i
    data = {
        'schema': 'qawm-M0-actual-committed-training-curves-v173',
        'created_local': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'checkpoint_sha256': '5333b263fdf6579189c6bd1805bb6bd634fa268d341a222ccfad174c2aa22082',
        'training_episodes': 10, 'new_committed_updates': 300,
        'global_update_range': [5369, 5668], 'effective_batch': 4,
        'total_loss': 'Reconstructed from float-valued logged loss terms and the per-phase protocol weights; not separately logged scalar.',
        'smoothing': 'Trailing arithmetic mean over up to10 recorded updates; chronological overview resets at each actual phase switch.',
        'validation_loss_available': False,
        'scope': 'Current checkpoint new-data joint training only; inherited pretraining and QAT excluded.',
        'event_note': 'Explicit event-positive slots in these committed rows are zero; visible_events also includes a separate RGB visual-attachment bag loss.',
        'source_receipts': receipts, 'phase_rows': phase_rows,
        'chronological_rows': all_rows, 'segments': segments, 'summary': summary,
    }
    (HERE/'TRAINING_CURVES_DATA.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    return data


def configure_style():
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({
        'font.family': 'Microsoft YaHei', 'font.size': 10,
        'axes.titlesize': 11, 'axes.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#A5ADB6', 'axes.linewidth': .6,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'text.color': '#23313F', 'axes.labelcolor': '#44505D',
        'xtick.color': '#667280', 'ytick.color': '#667280',
        'axes.unicode_minus': False, 'pdf.fonttype': 42,
    })


def overview(data):
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.7))
    fig.subplots_adjust(left=.065, right=.98, top=.78, bottom=.13, hspace=.5, wspace=.25)
    fig.text(.065, .95, 'QAWM-Contact · 主模型 M0 训练曲线', fontsize=21, fontweight='bold')
    fig.text(.065, .906, '完整架构  |  10 条训练轨迹  |  本轮 300 次有效更新  |  实际全局计数 5369—5668', fontsize=11, color='#576575')
    handles = [Line2D([0], [0], color=COLORS[p], lw=2, label=p+'（预测 '+p[1:]+' 步）') for p in PHASES]
    handles.append(Line2D([0], [0], color='#8B929A', lw=.9, alpha=.6, label='原始小批次损失'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.06, .88), frameon=False, ncol=4, fontsize=10)
    for ax, (metric, title) in zip(axes.flat, METRICS):
        for segment in data['segments']:
            rows = data['chronological_rows'][segment['start']-1:segment['end']]
            xs = [r['new_update'] for r in rows]
            ys = [r[metric] for r in rows]
            color = COLORS[segment['phase']]
            ax.axvspan(segment['start']-.5, segment['end']+.5, color=color, alpha=.055, lw=0)
            ax.plot(xs, ys, color='#929AA3', lw=.75, alpha=.53)
            ax.plot(xs, trailing_mean(ys), color=color, lw=2)
        ax.set_title(title, loc='left', pad=11, fontweight='bold')
        # Two actual H1 event-loss rows are zero. Keep them visible on a
        # linear event axis instead of silently dropping them on a log axis.
        ax.set_yscale('linear' if metric == 'visible_events' else 'log')
        if metric == 'visible_events':
            ax.set_ylim(bottom=0)
        ax.set_xlim(.5, 300.5)
        ax.set_xlabel('本轮累计有效更新次数（按真实顺序）')
        ax.set_ylabel('损失（无量纲，线性轴）' if metric == 'visible_events' else '损失（无量纲，对数轴）')
        ax.set_xticks([1, 50, 100, 150, 200, 250, 300])
        ax.grid(axis='y', which='major', color='#D8DEE5', lw=.6, alpha=.7)
    fig.text(.065, .061, '彩色粗线：过去最多 10 次记录的算术平均；切换阶段时重置。事件项使用线性轴保留真实零值，其余使用对数轴。', fontsize=9, color='#576575')
    fig.text(.065, .033, '来源：A100 / fixed10-grasp-repaired-v2 / runs/M0/H{1,5,10}/training.jsonl。总损失按日志分项与实际权重重建。', fontsize=8, color='#718091')
    return fig


def by_phase(data):
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 12))
    fig.subplots_adjust(left=.065, right=.98, top=.84, bottom=.105, hspace=.55, wspace=.25)
    fig.text(.065, .955, '分阶段查看：总损失、运动预测与视觉定位', fontsize=20, fontweight='bold')
    fig.text(.065, .915, '每列 100 次有效更新；阶段内编号不表示连续墙钟时间。全部纵轴为对数刻度。', fontsize=11, color='#576575')
    keys = ['weighted_total', 'motion_COM', 'coordinate']
    for j, phase in enumerate(PHASES):
        rows = data['phase_rows'][phase]
        for i, metric in enumerate(keys):
            ax = axes[i, j]
            ys = [r[metric] for r in rows]
            ax.plot(range(1, 101), ys, color=COLORS[phase], alpha=.28, lw=.9)
            ax.plot(range(1, 101), trailing_mean(ys), color=COLORS[phase], lw=2)
            ax.set_yscale('log'); ax.set_xlim(1, 100)
            ax.set_title(phase+' · '+KEY_TITLES[metric], loc='left', fontsize=10, fontweight='bold')
            ax.set_xlabel('阶段内有效更新次数'); ax.set_ylabel('损失（无量纲）')
            ax.grid(axis='y', which='major', color='#D8DEE5', lw=.6, alpha=.7)
            s = data['summary'][phase][metric]
            ax.text(.03, .95, f"前 20 次均值 {s['first20_mean']:.2f} → 后 20 次均值 {s['last20_mean']:.2f}",
                    transform=ax.transAxes, fontsize=8, va='top', color='#44505D',
                    bbox={'facecolor': 'white', 'alpha': .9, 'edgecolor': 'none', 'pad': 2.5})
    fig.text(.065, .055, '来源：同一主模型原始日志。浅色为原始损失，深色为过去最多 10 次记录的算术平均。', fontsize=9, color='#576575')
    fig.text(.065, .031, '这里展示训练损失；本批日志没有对应独立验证曲线。当前曲线不包含继承的预训练，也不包含 QAT。', fontsize=9, color='#576575')
    return fig


def write_canvas(data):
    # Existing managed workspace with other QAWM canvases.
    canvas = Path('C:/Users/吴家豪/.cursor/projects/c-Users-Documents/canvases/QAWM-Contact-main-training.canvas.tsx')
    payload = {'phases': data['phase_rows'], 'summary': data['summary'],
               'source': data['source_receipts'], 'date': data['created_local'],
               'metrics': METRICS}
    template = r'''import { H1, H2, LineChart, Select, Checkbox, useHostTheme, useState } from "cursor/canvas";
const DATA = __DATA__;
const METRICS = DATA.metrics;
const mean10 = (values: number[]) => values.map((_, i) => {
  const part = values.slice(Math.max(0, i-9), i+1);
  return part.reduce((a,b)=>a+b,0)/part.length;
});
export default function MainTraining() {
  const theme = useHostTheme();
  const [phase, setPhase] = useState("H10");
  const [log, setLog] = useState(true);
  const rows = (DATA.phases as Record<string, Array<Record<string, string|number>>>)[phase];
  const summary = (DATA.summary as Record<string, Record<string, {first20_mean:number,last20_mean:number}>>)[phase];
  const note = {fontSize:12, color:theme.text.secondary, lineHeight:1.7};
  const plot = (metric:string, title:string, height=230) => {
    const raw=rows.map(r=>Number(r[metric]));
    const smooth=mean10(raw);
    const actualLog=log && metric!=="visible_events";
    const transform=(values:number[])=>actualLog?values.map(v=>Math.log10(v)):values;
    const s=summary[metric];
    return <section key={metric} style={{minWidth:0,padding:"16px 0",borderTop:"1px solid "+theme.stroke.secondary}}>
      <H2>{title}</H2>
      <p style={note}>纵轴：{actualLog?"log10(损失)":"损失"}（无量纲） · 前20次均值 {s.first20_mean.toFixed(3)} → 后20次均值 {s.last20_mean.toFixed(3)}</p>
      <LineChart categories={rows.map(r=>String(r.phase_update))} height={height} beginAtZero={!actualLog}
        series={[{name:"原始有效更新损失",data:transform(raw),tone:"neutral"},{name:"过去最多10次记录的算术平均",data:transform(smooth),tone:"info"}]}/>
      <div style={{textAlign:"center",fontSize:12,color:theme.text.secondary}}>横轴：{phase} 阶段内有效优化器更新次数（1—100）</div>
      <p style={note}>来源：runs/M0/{phase}/training.jsonl · 全部100条 optimizer_committed 记录 · 每次B=4。先在原损失空间求平均，再按选项取log10；事件项固定线性轴，以保留真实零值。</p>
    </section>;
  };
  return <main style={{padding:24,maxWidth:1280,margin:"0 auto",color:theme.text.primary,background:theme.bg.editor,fontFamily:"system-ui, sans-serif"}}>
    <H1>QAWM-Contact 主模型训练曲线</H1>
    <p style={note}>完整 M0 · 同10条任务轨迹 · 本轮300次有效更新 · 全局优化器计数5369—5668 · 快照 {DATA.date.slice(0,16).replace("T"," ")}（上海时间）</p>
    <p style={note}>H1 / H5 / H10 分别预测未来1 / 5 / 10步，各完成100次更新。这里展示本轮联合训练；继承预训练与QAT另计。早期阶段交错执行，因此阶段内横轴不代表连续墙钟时间。</p>
    <div style={{display:"flex",gap:20,alignItems:"center",flexWrap:"wrap",padding:"16px 0"}}>
      <label style={{display:"flex",gap:10,alignItems:"center"}}>预测阶段 <Select value={phase} onChange={setPhase} options={[{value:"H1",label:"H1 · 1步预测"},{value:"H5",label:"H5 · 5步预测"},{value:"H10",label:"H10 · 10步预测"}]}/></label>
      <Checkbox checked={log} onChange={setLog} label="对数纵轴（log10损失）"/>
    </div>
    {plot("weighted_total","联合训练总损失（按实际权重重建）",320)}
    <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(320px,1fr))",gap:"8px 28px"}}>
      {METRICS.slice(1).map(([metric,title])=>plot(metric,title))}
      {plot("heatmap","当前视觉热图损失")}
    </div>
    <section style={{borderTop:"1px solid "+theme.stroke.primary,padding:"18px 0"}}>
      <H2>曲线的读法</H2>
      <p style={note}>总损失由日志中15项分量乘以实际训练权重求和重建；原日志没有单独保存总损失标量。单位均为各目标定义的无量纲损失，不能把数值直接当作微米定位误差。</p>
      <p style={note}>H10运动预测损失的前20次均值为36.710，后20次为36.699；尚未展示稳定下降。不同更新使用不同小批次，均值变化不等于固定验证集上的改善。本批日志没有对应独立验证曲线。</p>
      <p style={note}>可见事件项还包括RGB附着弱监督损失；显式事件标签记录中的正例槽为0。事件训练损失下降不能单独证明接触状态识别准确。</p>
      <p style={note}>数据已核对三个远程原始日志的SHA256，保留全部原始波动。原始日志目录：/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/runs/M0/。</p>
    </section>
  </main>;
}
'''
    canvas.write_text(template.replace('__DATA__', json.dumps(payload, ensure_ascii=False, separators=(',', ':'))), encoding='utf-8')
    return canvas


def main():
    data = build_data()
    configure_style()
    figures = [overview(data), by_phase(data)]
    for figure, name in zip(figures, ['M0-training-overview', 'M0-training-by-horizon']):
        figure.savefig(HERE/(name+'.png'), dpi=180, facecolor='white')
    with PdfPages(HERE/'M0-training-curves.pdf') as pdf:
        for figure in figures:
            pdf.savefig(figure, facecolor='white')
    for figure in figures:
        plt.close(figure)
    canvas = write_canvas(data)
    (HERE/'TRAINING_CURVES_SUMMARY.json').write_text(json.dumps(data['summary'], ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'canvas': str(canvas), 'updates': 300, 'phase_segments': data['segments'],
                      'exports': ['M0-training-overview.png','M0-training-by-horizon.png','M0-training-curves.pdf']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
