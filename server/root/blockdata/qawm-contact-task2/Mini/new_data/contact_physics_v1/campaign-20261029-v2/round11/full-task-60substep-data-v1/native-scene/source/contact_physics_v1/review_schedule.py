"""Prespecified diagnostic actions; independent of simulated state and dt."""
import math

def build_schedule(stages, initial_position, initial_aperture, cfg, release_speed):
    if release_speed <= 0:
        raise ValueError('Positive release speed required')
    position=list(initial_position); aperture=float(initial_aperture); result=[]
    displacement=cfg.max_translation_speed_m_s/cfg.control_hz
    aperture_displacement=cfg.max_aperture_speed_m_s/cfg.control_hz
    for phase,target,opening,hold in stages:
        delta=[float(b-a) for a,b in zip(position,target)]
        da=float(opening-aperture)
        cap=min(1.,release_speed/cfg.max_aperture_speed_m_s) if phase=='release' else 1.
        duration=max(max(abs(v)/displacement for v in delta),abs(da)/(aperture_displacement*cap))
        # Tolerance only removes roundoff at exact integer control intervals.
        count=max(1,math.ceil(duration-1e-10))
        if count>150:
            raise ValueError('Unexpected long diagnostic segment')
        for index in range(count):
            # Advance each axis at its limit, then use one final partial step.
            action=[math.copysign(min(1.,max(0.,abs(v)/displacement-index)),v) for v in delta]
            finger=math.copysign(min(cap,max(0.,abs(da)/aperture_displacement-index*cap)),da)
            result.append(dict(phase=phase,action=action+[0.,finger]))
        result.extend(dict(phase=phase+'-settle',action=[0.]*5) for _ in range(hold))
        position=list(target);aperture=float(opening)
    return result
