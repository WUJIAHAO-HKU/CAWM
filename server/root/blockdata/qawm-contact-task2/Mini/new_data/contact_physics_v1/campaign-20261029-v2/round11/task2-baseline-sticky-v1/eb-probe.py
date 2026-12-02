import run
original=run.initialize
def setup(plan,condition,out):
    return original(dict(plan,native_project_root=str(run.D/'eb-sdk')),condition,out)
run.initialize=setup
run.main()
