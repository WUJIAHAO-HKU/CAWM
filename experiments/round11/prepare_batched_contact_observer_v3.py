"""Keep posterior process priors independent of planner-only camera decorators."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
text = (HERE / 'contact_consistent_rgb_observer_v2.py').read_text(encoding='utf-8')
anchor = '    original=model._observe_rgb\n'
assert text.count(anchor) == 1
text = text.replace(anchor, anchor + '''    # Capture the full model before MPPI installs candidate-only decorators.
    # A process-prior update may select two rows of a four-row RGB batch;
    # it does not evaluate a candidate bank or require its camera broadcast.
    original_observe=model.observe
    full_world_imagine=model.imagine
    def posterior_observe(*args,**kwargs):
        planner_imagine=model.imagine
        model.imagine=full_world_imagine
        try:return original_observe(*args,**kwargs)
        finally:model.imagine=planner_imagine
''', 1)
anchor = '    model._observe_rgb=types.MethodType(observe,model);model._contact_consistent_RGB_installed=True\n'
assert text.count(anchor) == 1
text = text.replace(anchor, anchor + '    model.observe=posterior_observe\n', 1)
compile(text, 'contact_consistent_rgb_observer_v3.py', 'exec')
(HERE / 'contact_consistent_rgb_observer_v3.py').write_text(text, encoding='utf-8')

text = (HERE / 'stage_batched_observer_CPU_check.py').read_text(encoding='utf-8')
text = text.replace("D=R+'/batched-contact-observer-CPU-v1'", "D=R+'/batched-contact-observer-CPU-v2'")
text = text.replace('contact_consistent_rgb_observer_v2', 'contact_consistent_rgb_observer_v3')
text = text.replace("  s.put(str(HERE/'check_batched_observer_CPU.py'),D+'/check_batched_observer_CPU.py')", "  for name in ['batched_observer_fresh_owner.py','batched_observer_fresh_worker.py']:\n   s.put(str(HERE/name),D+'/'+name)")
text = text.replace("str(D/'check_batched_observer_CPU.py')", "str(D/'batched_observer_fresh_owner.py')")
text = text.replace("BATCHED_OBSERVER_CPU_CHECK_DEPLOY.json", "BATCHED_OBSERVER_CPU_CHECK_V2_DEPLOY.json")
compile(text, 'stage_batched_observer_CPU_v2.py', 'exec')
(HERE / 'stage_batched_observer_CPU_v2.py').write_text(text, encoding='utf-8')
print('Prepared scoped posterior/planner separation; active training/native untouched.')
