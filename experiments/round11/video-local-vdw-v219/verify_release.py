from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
rows=np.genfromtxt(D/'witness-3200.part.zoom',delimiter=',',names=True)
g=np.maximum(0,rows['gap_nm'])
s=np.clip((g-10)/10,0,1)
expected=25/(1+g)**2*(1-s*s*(3-2*s))
np.testing.assert_allclose(rows['force_nN'],expected,rtol=2e-10,atol=1e-10)
assert np.all(np.diff(rows['t'])>0)
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.2,3.8),layout='constrained')
ix=(g>0)&(g<21)
ax.scatter(g[ix],rows['force_nN'][ix],s=22,c='#007771',label='Integrated substeps')
dist=np.linspace(0,21,500);u=np.clip((dist-10)/10,0,1)
ax.plot(dist,25/(1+dist)**2*(1-u*u*(3-2*u)),c='#40566c',lw=1,label='Declared force law')
ax.set(xlabel='Nearest surface gap (nm)',ylabel='Dispersion attraction (nN)',title='Pull-off at the final contacting asperity');ax.legend(fontsize=8)
t0=21.71194
bx.plot((rows['t']-t0)*1e6,rows['force_nN'],color='#007771')
bx.set(xlim=(-5,15),xlabel='Time relative to 21.711940 s (µs)',ylabel='Dispersion attraction (nN)',title='Resolved release transient')
for a in (ax,bx):a.grid(alpha=.2)
fig.savefig(D/'last_contact.png',dpi=170);plt.close(fig)
summary=json.loads((D/'summary.json').read_text())
reference={r['trial']:r for r in summary}
for n in [800,1600,3200]:
    assert reference[f'placedcut-{n}-60-1']['final_success']
for trial in ['matchedlift','matchedslide']:
    assert not reference[trial]['final_supported']
print('Force-law samples and three timestep checks passed.')
members=['REPORT.txt','inputs.py','inputs.json','jaw_motion.dat','contact.cpp','measure.py','render.py','verify_release.py','run_remote.py',
    'summary.json','witness-3200.csv','witness-3200.part.events','witness-1600.part.events','witness-3200.part.zoom',
    'placedcut-1600-60-1.csv','matchedlift.csv','matchedslide.csv',
    'release_traces.png','last_contact.png','full_local_vdw_60fps.mp4','release_local_vdw_4x.mp4']
if (D/'REPORT.txt').is_file():
    hashes={f:hashlib.sha256((D/f).read_bytes()).hexdigest() for f in members}
    (D/'SHA256.json').write_text(json.dumps(hashes,indent=2))
    with zipfile.ZipFile(D/'local_vdw_delivery.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in [*members,'SHA256.json']:z.write(D/f,f)
    with zipfile.ZipFile(D/'local_vdw_delivery.zip') as z:assert z.testzip() is None
