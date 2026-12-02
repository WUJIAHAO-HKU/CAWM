"""Use the same declared contact detection range as the native scene."""
from dataclasses import replace
from pathlib import Path
import hashlib,json

def install(model,native_condition_path):
    document=json.loads(Path(native_condition_path).read_text())
    value=float(document['settings']['declared_config']['contact_offset_m'])
    if not 0<value<=5e-6:raise ValueError('Bounded declared native contact detection range required')
    previous=model.physics.cfg.contact_skin_m
    model.physics.cfg=replace(model.physics.cfg,contact_skin_m=value)
    model.cfg=replace(model.cfg,contact_skin_m=value)
    for name in ['_core','_repair_core','_core_signature','_repair_signature']:
        if hasattr(model.physics,name):setattr(model.physics,name,None)
    return dict(schema='qawm-matched-native-contact-activation-v19',previous_m=previous,contact_activation_m=value,
        source='Declared frozen native condition, no simulator state',native_scene_or_success_criteria_changed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
