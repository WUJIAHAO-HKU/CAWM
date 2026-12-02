"""Matched contact replay with a finite-patch torsional friction ablation."""
from pathlib import Path
import json,subprocess,concurrent.futures
D=Path(__file__).resolve().parent;V=Path('/root/blockdata/qawm-video-v222')
source=(V/'contact.cpp').read_text().replace('struct Simulation{','struct Simulation{\n double twist[2]{}, patch_radius=0;')
needle='total.add(contact_force,a);'
assert source.count(needle)==1
source=source.replace(needle,needle+'''
   // Test finite patch twist resistance only, holding translational law fixed.
   if(gap>=0)twist[i]=0;
   else if(patch_radius>0){
    const double w=dot(cube.omega,outward);
    const double N=std::max(0.,-dot(repulsion,outward));
    const double tangent=len(repulsion+outward*N);
    const double available=std::sqrt(std::max(0.,.36*N*N-tangent*tangent));
    const double limit=.6*patch_radius*available;
    const double kt=9000*patch_radius*patch_radius,ct=.025*patch_radius*patch_radius;
    twist[i]+=dt*w;
    double torque=clamp(-kt*twist[i]-ct*w,-limit,limit);
    twist[i]=-(torque+ct*w)/kt;
    total.m=total.m+outward*torque;
   }
''')
source=source[:source.index('int main(int argc,char**argv)')]+'''
int main(int argc,char**argv){
 Simulation sim{};sim.patch_radius=std::stod(argv[1]);sim.peak=25;sim.d0=.001;
 int n=std::stoi(argv[2]);std::ifstream f("motion.dat");f>>sim.cube.p.x>>sim.cube.p.y>>sim.cube.p.z;
 std::ofstream out(argv[3]);out<<std::setprecision(12);
 Jaw prev,cur;int k=0;
 while(f>>cur.p[0].x>>cur.p[0].y>>cur.p[0].z>>cur.p[1].x>>cur.p[1].y>>cur.p[1].z){
  for(V& p:cur.p)p.z+=30;
  if(k==0)prev=cur;
  Jaw vel;for(int j=0;j<2;j++)vel.p[j]=(cur.p[j]-prev.p[j])*120;
  double dt=1./(120*n);Reading r;
  for(int s=1;s<=n;s++){Jaw m;for(int j=0;j<2;j++)m.p[j]=prev.p[j]+vel.p[j]*(dt*s);r=sim.step(m,vel,(k+s/(double)n)/120.,dt);}
  auto& c=sim.cube;out<<(k+1)/120.<<' '<<c.p.x<<' '<<c.p.y<<' '<<c.p.z<<' '<<c.omega.x<<' '<<c.omega.y<<' '<<c.omega.z<<' '<<r.force<<' '<<r.support<<' '<<r.minz<<'\\n';
  k++;prev=cur;
 }
}
'''
(D/'spin.cpp').write_text(source)
subprocess.run(['g++','-std=c++17','-O3',str(D/'spin.cpp'),'-o',str(D/'spin')],check=True)
rows=[json.loads(l) for l in (V/'native-r1/trace.jsonl').read_text().splitlines()]
with (D/'motion.dat').open('w') as f:
 print(*json.loads((V/'native-r1/binding.json').read_text())['initial_um'],file=f)
 for row in rows:print(*row['mount_um'][0],*row['mount_um'][1],file=f)
def execute(case):
 radius,n=case;subprocess.run([str(D/'spin'),str(radius),str(n),str(D/f'spin-{radius}-{n}.dat')],check=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 list(pool.map(execute,[(0,32000),(0,64000),(.05,32000),(.2,32000),(.5,32000)]))
print('Done',flush=True)
