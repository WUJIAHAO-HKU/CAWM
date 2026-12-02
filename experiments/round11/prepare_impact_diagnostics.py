"""Common-random-action contact-margin diagnostics; never training results."""
from pathlib import Path
import hashlib,json,shutil

R=Path(__file__).resolve().parent.parent
parent=R/'contact-equilibrium-random-v4'
root=R/'impact-contact-margin-diagnostic-v1';root.mkdir(exist_ok=False)
catalogue=json.loads((parent/'reset-catalogue.json').read_text())
base_entry=catalogue['entries'][1]
for index,margin in enumerate((.5e-6,2e-6,5e-6)):
 out=root/('margin-'+str(index));out.mkdir()
 for p in parent.iterdir():
  if p.is_file() and p.suffix in ('.py','.json','.sh') and not p.name.startswith(('TARGET_', 'SOURCE_')):
   shutil.copy2(p,out/p.name)
 for folder in ('source','private_geometry'):shutil.copytree(parent/folder,out/folder)
 cfg=json.loads((out/'scene-config.json').read_text());cfg['contact_offset_m']=margin
 (out/'scene-config.json').write_text(json.dumps(cfg,indent=2))
 # Keep the original friction-anchor distance, adhesion range, rest offsets,
 # force limits, timestep, geometry, inertia and controller gains unchanged.
 arm=out/'source/contact_physics_v1/arm_environment.py'
 text=arm.read_text();assert text.count('c.contact_offset_m*self.u*5')==2
 arm.write_text(text.replace('c.contact_offset_m*self.u*5','(.5e-6)*self.u*5'))
 seed=2026111200+index
 entry=dict(base_entry,episode_seed=seed,reset_group='impact-diagnostic-'+str(seed),action_seed=2026111131)
 (out/'reset-catalogue.json').write_text(json.dumps(dict(entries=[entry]),indent=2))
 p=out/'training_runner.py';s=p.read_text()
 s=s.replace("training_allowed=True","training_allowed=False")
 start=s.index("  if before!=after:raise RuntimeError('Physical properties changed beyond camera-only arm source')")
 end=s.index("  cad=a.root/",start)
 s=s[:start]+'''  physical=actual['full_condition_sha256']
  save(out/'full-condition.json',dict(full_condition_sha256=physical,diagnostic_only=True,
   training_authorized=False,contact_generation_margin_m=cfg.contact_offset_m,
   original_settings=reference['settings'],actual_settings=actual['settings'],
   law_parameters_timestep_masses_controller_and_geometry_preserved=True))
''' +s[end:]
 s=s.replace('np.random.default_rng(a.episode)','np.random.default_rng(entry[\'action_seed\'])')
 s=s.replace('range(16)','range(4)').replace('target_transitions=16','target_transitions=4')
 s=s.replace('episode_steps=17','episode_steps=5').replace('requested_observations=17','requested_observations=5')
 s=s.replace("training_authorized=bool(failure is None and writer.next_step==16)","training_authorized=False")
 s=s.replace("allowed_training_stage='new_training_curriculum_only_if_whole_episode_clean'","allowed_training_stage='diagnostic_only_no_training'")
 p.write_text(s)
 (out/'DIAGNOSTIC_PROTOCOL.json').write_text(json.dumps(dict(scope='Private simulation-collision diagnostic; no learned policy or training demonstration',
  seed=seed,common_action_seed=2026111131,requested_controls=4,contact_offset_m=margin,
  friction_anchor_threshold_m=2.5e-6,physics_hz=4000,control_hz=10,grip_force_limit_n=3e-8,
  unchanged_acceptance_threshold_m=-1e-7,training_authorized=False,formal_task_SR=None),indent=2))
 files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*')
        if p.is_file() and p.name!='SOURCE_MANIFEST.json' and '__pycache__' not in p.parts}
 (out/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2))
launcher=(R/'operations/run_contact_collection_v4.sh').read_text()
start=launcher.index('for seed in ')
launcher=launcher[:start]+'''for index in 0 1 2; do
  R="$P/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/impact-contact-margin-diagnostic-v1/margin-$index"
  seed=$((2026111200 + index))
  timeout --signal=TERM --kill-after=30 1800 "$P/envs/isaac-glibc235/bin/python" -u "$R/training_runner.py" --root "$R" --project "$P" --episode "$seed" > "$R/launch.log" 2>&1 || true
done
'''
(R/'operations/run_impact_diagnostics.sh').write_text(launcher)
print(root)
