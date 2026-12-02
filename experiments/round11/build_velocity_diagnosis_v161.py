"""Generate a single-case public-RGB velocity intervention; keep v158 results intact."""
from pathlib import Path

L = Path(__file__).resolve().parent
text = (L / 'diagnose_transition_components_v158.py').read_text(encoding='utf-8')
text = text.replace('TRANSITION_COMPONENTS_V158', 'TRANSITION_COMPONENTS_V161')
text = text.replace('TRANSITION_COMPONENTS_ERROR_V158', 'TRANSITION_COMPONENTS_ERROR_V161')
text = text.replace('for control in [55, 65, 70, 74]:', 'for control in [74]:')
text = text.replace('RGB_pose_corrected_belief', 'RGB_pose_velocity_corrected_belief')
text = text.replace('initial_velocity_unchanged=True', 'initial_velocity_unchanged=False')
anchor = '        with torch.no_grad():\n            _, _, spatial = model.vision.encode(o.rgb)'
replacement = '''        prior_public = torch.load(E / ('public-observation-%03d.pt' % (control - 1)), map_location='cpu', weights_only=True)
        prior_images = prior_public['rgb'][0].numpy().transpose(0, 2, 3, 1)
        prior_fit = fit(dict(zip(('fixed_detail', 'wrist'), prior_images)),
            prior_public['intrinsic'][0].numpy(), prior_public['camera_to_world'][0].numpy(),
            50e-6, config=config, previous_rotation=fitted['rotation_matrix'])
        if not prior_fit['accepted']:
            output['cases'].append(dict(control=control, phase='previous_RGB_fit_rejected', reason=prior_fit['reason']))
            save(output)
            continue
        from scipy.spatial.transform import Rotation
        public_velocity = (fitted['position_m'] - prior_fit['position_m']) / model.cfg.dt_s
        public_omega = Rotation.from_matrix(fitted['rotation_matrix'] @ prior_fit['rotation_matrix'].T).as_rotvec() / model.cfg.dt_s
        corrected.physical = replace(corrected.physical,
            object_velocity_m_s=torch.as_tensor(public_velocity, dtype=raw.hidden.dtype)[None],
            object_angular_velocity_rad_s=torch.as_tensor(public_omega, dtype=raw.hidden.dtype)[None])
        with torch.no_grad():
            _, _, spatial = model.vision.encode(o.rgb)'''
assert text.count(anchor) == 1
text = text.replace(anchor, replacement, 1)
text = text.replace("RGB_pose_fit_metrics=fitted['metrics'], forecasts=[])",
                    "RGB_pose_fit_metrics=fitted['metrics'], previous_RGB_fit_metrics=prior_fit['metrics'], public_velocity_m_s=public_velocity.tolist(), public_omega_rad_s=public_omega.tolist(), forecasts=[])")
text = text.replace('initial pose intervention from RGB only', 'initial pose and velocity intervention from consecutive RGB only')
compile(text, '<velocity-diagnosis-v161>', 'exec')
(L / 'diagnose_velocity_components_v161.py').write_text(text, encoding='utf-8')
