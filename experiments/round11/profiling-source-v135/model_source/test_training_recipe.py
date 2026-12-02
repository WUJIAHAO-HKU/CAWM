"""CPU scheduling/optimizer-state tests only; no model training or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ast,copy,hashlib,json,unittest
import torch
from training_recipe import load_bound_recipe,phase_hyperparameters,apply_phase_hyperparameters,geometry_weight

ROOT=Path(__file__).parent
RECIPE=json.loads((ROOT/'training-recipe-contract.json').read_text())
def optimizer():
    a=torch.nn.Parameter(torch.tensor(1.));b=torch.nn.Parameter(torch.tensor(2.))
    opt=torch.optim.AdamW([dict(params=[a],qawm_role='vision',lr=3e-4),dict(params=[b],qawm_role='other',lr=1e-4)],weight_decay=1e-4)
    # Synthetic optimizer memory: no optimizer.step or learned-model update.
    for param in (a,b):opt.state[param]=dict(step=torch.tensor(7.),exp_avg=torch.tensor(.25),exp_avg_sq=torch.tensor(.5))
    return opt
def campaign():
    return dict(training_recipe_contract='recipe.json',immutable_campaign_files=['recipe.json'],
        observation_grounding=dict(optimizer_updates=1000,effective_batch=16),
        float_joint=dict(effective_batch=4,schedule=[dict(H=h,motion_bearing_optimizer_updates=100) for h in (1,5,10)],
            optimizer='AdamW',learning_rate=1e-4,vision_learning_rate=1e-5,weight_decay=1e-4,known_CAD_nonpenetration=dict(weight=1.)))

class RecipeContracts(unittest.TestCase):
    def test_course_uses_committed_counter_at_boundaries(self):
        self.assertEqual([geometry_weight(RECIPE,'grounding',n) for n in (0,499,500,749,999,1000)],[0.,0.,.002,.5,1.,1.])
        for phase in ('H1','H5','H10'):self.assertEqual(geometry_weight(RECIPE,phase,0),1.)
        for bad in (-1,True,1.5):
            with self.assertRaises(ValueError):geometry_weight(RECIPE,'grounding',bad)
    def test_ground_to_joint_lr_is_applied_after_restore(self):
        opt=optimizer();saved=copy.deepcopy(opt.state_dict());before=[p.detach().clone() for g in opt.param_groups for p in g['params']]
        opt.param_groups[0]['lr']=1e-5;opt.load_state_dict(saved)
        self.assertEqual(opt.param_groups[0]['lr'],3e-4)
        moments=copy.deepcopy(opt.state_dict()['state'])
        audit=apply_phase_hyperparameters(opt,RECIPE,'H1',optimizer_was_restored=True)
        self.assertEqual([g['lr'] for g in opt.param_groups],[1e-5,1e-4])
        self.assertEqual(audit['previous_groups'][0]['learning_rate'],3e-4)
        for key,state in moments.items():
            for name,value in state.items():self.assertTrue(torch.equal(value,opt.state_dict()['state'][key][name]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,[p for g in opt.param_groups for p in g['params']])))
    def test_same_phase_resume_preserves_effective_lr(self):
        opt=optimizer()
        for phase,expected in (('grounding',3e-4),('H5',1e-5),('H10',1e-5)):
            saved=copy.deepcopy(opt.state_dict());opt.load_state_dict(saved)
            apply_phase_hyperparameters(opt,RECIPE,phase,optimizer_was_restored=True)
            self.assertEqual(opt.param_groups[0]['lr'],expected)
    def test_formal_requires_immutable_exact_recipe(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'recipe.json';path.write_text(json.dumps(RECIPE));cp=campaign()
            loaded,_=load_bound_recipe(cp,directory,formal=True);self.assertEqual(loaded,RECIPE)
            bad=copy.deepcopy(RECIPE);bad['grounding']['vision_learning_rate']=1e-5;path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):load_bound_recipe(cp,directory,formal=True)
            path.write_text(json.dumps(RECIPE));cp['immutable_campaign_files']=[]
            with self.assertRaises(ValueError):load_bound_recipe(cp,directory,formal=True)
    def test_budgets_cannot_silently_change(self):
        with TemporaryDirectory() as directory:
            (Path(directory)/'recipe.json').write_text(json.dumps(RECIPE))
            for field in ('ground','jointH','jointB'):
                cp=campaign()
                if field=='ground':cp['observation_grounding']['optimizer_updates']=500
                elif field=='jointH':cp['float_joint']['schedule'][2]['H']=5
                else:cp['float_joint']['effective_batch']=1
                with self.assertRaises(ValueError):load_bound_recipe(cp,directory,formal=True)
    def test_trainer_applies_lr_after_state_load_and_uses_completed_count(self):
        tree=ast.parse((ROOT/'train_full_joint.py').read_text());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        restore=[n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='load_state_dict' and isinstance(n.func.value,ast.Name) and n.func.value.id=='optimizer']
        apply=[n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=='apply_phase_hyperparameters']
        self.assertEqual(len(restore),1);self.assertEqual(len(apply),1);self.assertGreater(apply[0],restore[0])
        geometry=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='geometry_weight']
        self.assertEqual(len(geometry),1);self.assertIsInstance(geometry[0].args[2],ast.Subscript)
    def test_data_loss_and_objectives_bitwise_unchanged(self):
        expected={'joint_data.py':'0599d90bb27552e5a6fd93ff299cfca16aede435b31f843e5b71d560e6e0bfbb',
            'joint_losses.py':'d55cf391f0fbe43520ae1870004309ab98dba2d30bc7e88efe9bcc605be32c28',
            'joint_objective.py':'ff55f108b2817dbb2d3b6779cdb75e152cb122592526176ca7b48997d45a1948'}
        for filename,digest in expected.items():self.assertEqual(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),digest)

if __name__=='__main__':unittest.main(verbosity=2)
