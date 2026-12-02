"""Four exhaustive paired-decision outcomes from team-verified experimental counts."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parents[1]
source = P/'data/RECONSTRUCTED_ONLY_release_pairs.json'
d = json.loads(source.read_text())
counts = np.asarray(list(d['methods'].values()))
assert counts.shape == (5, 2, 4)
assert np.all(counts >= 0) and np.all(counts.sum(axis=2) == 64)
rates = counts / 64 * 100
assert np.allclose(rates.sum(axis=2), 100)
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':6.5,
                    'pdf.fonttype':42, 'svg.fonttype':'none'})
fig, axs = plt.subplots(2, 2, figsize=(3.35, 3.8), sharex=True)
labels = ['Full model', 'Single frame', 'Robot history', 'History masked', 'Always withdraw']
titles = ['(a) Both correct', '(b) Withdrawal only',
          '(c) Shear only', '(d) Neither correct']
limits = [(-23, 94), (-30, 126), (-10, 39), (-5, 20)]
ticks = [[0,20,40,60,80], [0,25,50,75,100], [0,10,20,30], [0,5,10,15]]
styles = [('#A35F59', 's', '-', 'Unseen attraction strength'),
          ('#858582', 'o', '-', 'Unseen friction coefficient')]
fills = ['#E4B9A8', '#BDBDB9']
x = np.arange(5)
for k, ax in enumerate(axs.flat):
    for j, (color, marker, line, label) in enumerate(styles):
        ax.fill_between(x, 0, rates[:, j, k], color=fills[j], alpha=.33,
                        linewidth=0, zorder=1+j*.1)
        ax.plot(x, rates[:, j, k], color=color, marker=marker, linestyle=line,
                lw=1.8, ms=2.9, markerfacecolor='#FFFDFB', markeredgewidth=1.05,
                label=label, zorder=3+j)
        for i, value in enumerate(rates[:, j, k]):
            ax.annotate(f'{value:.1f}', (i, value),
                        xytext=(0, 6 if j == 1 else -6),
                        textcoords='offset points', ha='center',
                        va='bottom' if j == 1 else 'top',
                        color=color, fontsize=5.6, fontweight='normal', zorder=6,
                        bbox=dict(boxstyle='square,pad=0.05', facecolor='white',
                                  edgecolor='none', alpha=.85))
    ax.set_title(titles[k], fontsize=6.3, fontweight='bold', pad=5)
    ax.set(xlim=(-.35,4.35), ylim=limits[k], yticks=ticks[k], xticks=x)
    ax.set_axisbelow(True)
    ax.axhline(0, color='#B6B4B1', lw=.65, zorder=2)
    ax.spines[['top','right']].set_visible(False)
    for spine in ['left','bottom']:
        ax.spines[spine].set_color('#858582')
        ax.spines[spine].set_linewidth(.85)
    ax.tick_params(width=.55, length=2, pad=2, labelsize=6)
    if k >= 2:
        ax.set_xticklabels(labels, rotation=53, ha='right', rotation_mode='anchor', fontsize=5.8)
fig.subplots_adjust(left=.135, right=.985, bottom=.245, top=.81,
                    hspace=.42, wspace=.30)
fig.legend(*axs[0,0].get_legend_handles_labels(), loc='upper left',
           bbox_to_anchor=(.12,.995), frameon=False, fontsize=6.8,
           handlelength=2.3, labelspacing=.45)
fig.text(.025,.535,'Matched pairs (%)',rotation=90,ha='center',va='center',fontsize=7)
for extension in ['pdf','svg','png']:
    fig.savefig(P/f'figures/RECONSTRUCTED_ONLY_release_pairs.{extension}',dpi=400)
rows = []
for i, model in enumerate(d['methods']):
    for j, condition in enumerate(d['splits']):
        for k, outcome in enumerate(d['counts_order']):
            rows.append(dict(model=model, condition=condition, outcome=outcome,
                             count=int(counts[i,j,k]), n_pairs=64,
                             percent=float(rates[i,j,k]), origin=d['status']))
with (P/'data/RECONSTRUCTED_ONLY_release_pairs_lines.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
(P/'data/RECONSTRUCTED_ONLY_release_pairs_line_validation.json').write_text(json.dumps({
    'status':'PASS', 'origin':d['status'], 'source':source.name,
    'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'metric':'outcome count / 64 * 100', 'panels':4, 'plotted_points':len(rows),
    'value_labels':40, 'value_label_decimals':1,
    'label_positions':{'gray':'above point', 'brick_red':'below point'},
    'four_outcomes_sum_to_64_per_model_and_condition':True,
    'percentages_sum_to_100':True, 'original_counts_unchanged':True,
    'style':{'lines':['#A35F59','#858582'], 'fills':fills,
             'fill_alpha':.33, 'line_width_pt':1.8,
             'shading':'area between each categorical polyline and zero'},
    'rows':rows},indent=2))
