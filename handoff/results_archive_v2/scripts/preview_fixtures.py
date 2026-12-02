"""Static scientific preview of synthetic fixture records (not paper results)."""
from pathlib import Path
import json,h5py,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'synthetic/full_records';O=ROOT/'reproduced';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
colors=['#487BAF','#C27B3C','#418550']
for color,name in zip(colors,['stable_release','retained_adhesion','off_target']):
    with h5py.File(D/'episodes'/name/'streams.h5') as f:
        t=f['physics/time_s'][:];s=f['physics/cube_state'][:]
        ax[0,0].plot(s[:,0]*1e6,s[:,2]*1e6,color=color,label=name.replace('_',' '))
        if name=='stable_release':
            ax[0,1].plot(t,f['physics/adhesion_force_N'][:,1,0]*1e9,color=colors[0],label='right attraction')
            ax[0,1].plot(t,f['physics/contact_force_N'][:,2,2]*1e9,color=colors[2],label='platform net force')
            ax[0,2].imshow(f['observation/rgb'][65,1]);ax[0,2].axis('off')
    if name=='stable_release':
        steps=[json.loads(x) for x in (D/'episodes'/name/'controls.jsonl').read_text().splitlines()]
        with h5py.File(D/'episodes'/name/steps[65]['plan_file']) as f:
            paths=f['predicted_state'][-1,:,:,:3]*1e6;best=int(f['best_sample_index'][-1])
            for i,path in enumerate(paths):ax[1,0].plot(path[:,0],path[:,1],color='#C27B3C' if i==best else '#70A8CF',lw=2 if i==best else .6)
for name,color in zip(['M0','A2_pooled','contact_QAT'],colors):
    rows=[json.loads(x) for x in (D/'training'/name/'updates.jsonl').read_text().splitlines()]
    ax[1,1].semilogy([r['update'] for r in rows],[r['loss_total'] for r in rows],label=name+' toy',color=color)
with h5py.File(D/'precision/paired_outputs.h5') as f:
    err=np.abs(f['w8a8'][0]-f['fp32'][0]);im=ax[1,2].imshow(err,aspect='auto',cmap='magma');fig.colorbar(im,ax=ax[1,2],label='absolute error')
for a,title,x,y in [(ax[0,0],'Prescribed cube paths','x (um)','z (um)'),(ax[0,1],'Surrogate forces','time (s)','force (nN)'),
 (ax[1,0],'Analytic candidate forecasts','x (um)','y (um)'),(ax[1,1],'32D toy optimizer losses','update','quadratic loss'),(ax[1,2],'Toy W8A8 versus FP32','hidden channel','probe action')]:
    a.set(title=title,xlabel=x,ylabel=y)
ax[0,2].set_title('Schematic wrist input')
for a in [ax[0,0],ax[0,1],ax[1,1]]:a.legend(fontsize=7)
fig.suptitle('SYNTHETIC FORMAT TESTS — NOT QAWM EXPERIMENTAL RESULTS',weight='bold',color='#B3323B')
fig.savefig(O/'synthetic_fixture_preview.png',dpi=150);fig.savefig(O/'synthetic_fixture_preview.pdf')
print('Wrote reproduced/synthetic_fixture_preview.png and .pdf')
