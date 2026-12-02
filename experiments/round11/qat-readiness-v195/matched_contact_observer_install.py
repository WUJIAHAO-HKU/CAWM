from visual_task_potential_v1 import install as task_potential
def install(model):
    # Float joint training explicitly initializes this runtime flag too.
    # Keep strict full-chain rejection; do not bypass chain_abort's contract.
    model.training_abort_on_invalid_chain=True
    result=dict(strict_training_chain_abort_initialized=True,native_full_model_observation_unchanged=True,task_score=task_potential(model))
    model._matched_contact_observer=result
    return result
