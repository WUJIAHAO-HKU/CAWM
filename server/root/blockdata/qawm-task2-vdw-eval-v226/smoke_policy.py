class Smoke:
    def reset(self,seed):self.i=0
    def act(self,obs):
        self.i+=1
        return ([0.015,-0.015,0.,0.05,0.10] if self.i<=2 else [0.]*5),{}
def make_policy():return Smoke()
