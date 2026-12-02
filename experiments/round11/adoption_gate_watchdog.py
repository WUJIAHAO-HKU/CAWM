"""Always release a short scheduler handoff gate, including on adoption failure."""
from pathlib import Path
import json,time
T=Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference')
gate=T/'operations/exact-normal-v17-native-and-loss-maintenance.json'
activation=Path('/opt/qawm-contact/round11/selected-adjoint-adoption-v19-r2/ACTIVATION.json')
deadline=time.time()+180;reason='bounded_adoption_wait_expired_old_backend_continues'
try:
    while time.time()<deadline:
        if activation.exists():
            status=json.loads(activation.read_text())
            if status['phase'] in ['qualified_adjoint_owners_active','activation_failed']:
                reason=status['phase'];break
        time.sleep(2)
finally:
    value=json.loads(gate.read_text());value.update(phase='complete',gate_release_reason=reason,epoch=time.time())
    temporary=gate.with_suffix('.pending');temporary.write_text(json.dumps(value,indent=2));temporary.replace(gate)
