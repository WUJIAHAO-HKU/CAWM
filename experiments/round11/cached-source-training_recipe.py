"""Explicit phase hyperparameters and resume-safe grounding curriculum."""
from pathlib import Path
import hashlib,json,math

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_bound_recipe(campaign,root,*,formal):
    source=Path(__file__).with_name('training-recipe-contract.json')
    recipe=json.loads(source.read_text())
    if formal:
        name=campaign.get('training_recipe_contract')
        if not name or name not in campaign['immutable_campaign_files']:raise ValueError('Explicit immutable curriculum recipe contract required')
        target=(Path(root)/name).resolve()
        if not target.is_relative_to(Path(root).resolve()) or not target.is_file():raise ValueError('Campaign recipe file missing/outside campaign')
        if json.loads(target.read_text())!=recipe:raise ValueError('Campaign recipe differs from this training release')
        ground=campaign['observation_grounding'];joint=campaign['float_joint']
        schedule=[(row['H'],row['motion_bearing_optimizer_updates']) for row in joint['schedule']]
        if (ground['optimizer_updates'],ground['effective_batch'])!=(recipe['grounding']['updates'],recipe['grounding']['effective_batch']):raise ValueError('Grounding budget differs from matched recipe')
        if schedule!=[(H,recipe['joint']['updates_per_horizon']) for H in recipe['joint']['horizons']] or joint['effective_batch']!=recipe['joint']['effective_batch']:raise ValueError('Joint H/batch/update budget differs from recipe')
        if joint['learning_rate']!=recipe['joint']['other_learning_rate'] or joint['vision_learning_rate']!=recipe['joint']['vision_learning_rate']:raise ValueError('Joint LR differs from explicit recipe')
        if joint['optimizer']!=recipe['optimizer'] or joint['weight_decay']!=recipe['weight_decay'] or joint['known_CAD_nonpenetration']['weight']!=recipe['joint']['geometry_weight']:raise ValueError('Joint optimizer/geometry contract differs from recipe')
    return recipe,sha(source)

def phase_hyperparameters(recipe,phase_key):
    if phase_key=='grounding':part=recipe['grounding']
    elif phase_key in tuple('H'+str(H) for H in recipe['joint']['horizons']):part=recipe['joint']
    else:raise ValueError('Unknown training phase')
    return dict(vision_learning_rate=part['vision_learning_rate'],other_learning_rate=part['other_learning_rate'],
        weight_decay=recipe['weight_decay'])

def apply_phase_hyperparameters(optimizer,recipe,phase_key,*,optimizer_was_restored):
    """Always call AFTER load_state_dict, preserving all optimizer moments."""
    if len(optimizer.param_groups)!=2 or [g.get('qawm_role') for g in optimizer.param_groups]!=['vision','other']:raise ValueError('Explicit ordered vision/other optimizer groups required')
    effective=phase_hyperparameters(recipe,phase_key)
    previous=[dict(role=g['qawm_role'],learning_rate=g['lr'],weight_decay=g['weight_decay']) for g in optimizer.param_groups]
    for group,key in zip(optimizer.param_groups,('vision_learning_rate','other_learning_rate')):
        group['lr']=effective[key];group['weight_decay']=effective['weight_decay']
    return dict(application='after optional optimizer.load_state_dict',optimizer_was_restored=bool(optimizer_was_restored),
        phase_key=phase_key,previous_groups=previous,
        effective_groups=[dict(role=g['qawm_role'],learning_rate=g['lr'],weight_decay=g['weight_decay']) for g in optimizer.param_groups])

def geometry_weight(recipe,phase_key,completed_optimizer_updates):
    if type(completed_optimizer_updates) is not int or completed_optimizer_updates<0:raise ValueError('Completed optimizer count must be a nonnegative integer')
    phase_hyperparameters(recipe,phase_key)
    if phase_key!='grounding':return recipe['joint']['geometry_weight']
    g=recipe['grounding'];done=completed_optimizer_updates
    if done<g['geometry_zero_updates']:return 0.
    return g['geometry_final_weight']*min(1.,(done-g['geometry_zero_updates']+1)/g['geometry_ramp_updates'])
