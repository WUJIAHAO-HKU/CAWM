"""Record reset and every actual post-action dual RGB without altering control."""
from pathlib import Path
import hashlib,json,time
import torch

def install(bridge,output,*,decisions=300):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    original_reset=bridge.reset;original_step=bridge.step
    state=dict(schema='qawm-full-task-original-RGB-recording-v1',expected_controls=decisions,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        captured_frames=0,executed_controls=0,source='actual reset/step PublicObservation return',
        generated_or_rerendered_frames=False,action_selection_changed=False,
        role=bridge.plan['split'],training_admission='Separate from frozen datasets; recording does not authorize training or formal-result promotion')
    def save(**values):
        state.update(values,epoch=time.time());tmp=root/'STATUS.pending';tmp.write_text(json.dumps(state,indent=2));tmp.replace(root/'STATUS.json')
    def capture(observation,index):
        value=observation if isinstance(observation,dict) else observation.__dict__
        public={k:v.detach().cpu().clone() for k,v in value.items()}
        assert public['rgb'].shape==(1,2,3,512,512) and public['rgb'].dtype==torch.uint8
        path=root/('public-observation-%03d.pt'%index)
        if path.exists():raise RuntimeError('A recorded actual state cannot be overwritten')
        tmp=path.with_suffix('.pending');torch.save(public,tmp);tmp.replace(path)
        state['captured_frames']+=1
    def reset(seed):
        observation=original_reset(seed);capture(observation,0)
        save(phase='recording_full_actual_task',episode_seed=int(seed),executed_controls=0)
        return observation
    def step(action):
        observation=original_step(action)
        capture(observation,bridge.control)
        logged=action.detach().cpu().tolist() if hasattr(action,'detach') else list(action)
        with (root/'executed-actions.jsonl').open('a') as f:
            f.write(json.dumps(dict(control=bridge.control,action=logged))+chr(10))
        save(phase='recording_full_actual_task',executed_controls=bridge.control)
        return observation
    def finalize(record):
        complete=record['executed_controls']==decisions and state['captured_frames']==decisions+1
        endpoint=record.get('endpoint') or {}
        save(phase='complete_full_task_recording' if complete else 'terminal_incomplete_task_recording',
            executed_controls=record['executed_controls'],actual_outcome=record['outcome'],
            complete_fixed_horizon_recorded=complete,actual_success=record['success'] is True,
            endpoint=endpoint,public_frames_include_final_post_action_state=complete)
    bridge.reset=reset;bridge.step=step;save(phase='await_actual_reset')
    return dict(status=state,finalize=finalize,root=str(root))
