"""Development MPPI score scaling, using predicted returns only.

All candidate actions, importance correction, feasibility masks and the final
weighted-mean rollout stay in the original MPPI. Equal returns remain equal;
no analytic task direction or simulator information enters this operation.
"""
import sys


def install(planner):
    import torch
    module=next(sys.modules[base.__module__] for base in planner.__class__.__mro__
                if base.__module__ in sys.modules and
                hasattr(sys.modules[base.__module__], 'mppi_update'))
    original=module.mppi_update
    records=[]

    def update(proposals,scores,valid,temperature,**kwargs):
        supported=scores[valid]
        scale=supported.std(unbiased=False) if len(supported)>1 else scores.new_tensor(0.)
        # Degenerate/identical returns contain no evidence to sharpen weights.
        # Retain the nominal setting rather than fabricating a preference.
        usable=bool(torch.isfinite(scale) and scale>1e-6)
        actual=float(scale)*float(temperature) if usable else float(temperature)
        mean,weights=original(proposals,scores,valid,actual,**kwargs)
        records.append(dict(score_standard_deviation=float(scale),nominal_temperature=float(temperature),
            actual_temperature=actual,normalization_applied=usable,
            effective_candidates=float(1/weights.square().sum()),maximum_weight=float(weights.max()),
            inputs='predicted task returns and the existing feasibility mask only',development_only=True))
        return mean,weights

    module.mppi_update=update
    return records
