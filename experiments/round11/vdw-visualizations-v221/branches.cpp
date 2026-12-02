// Deterministic branching from the complete live contact state, including tangential history.
#define main original_v219_entry
#include "/root/blockdata/qawm-video-v220/contact.cpp"
#undef main
#include <omp.h>
struct Point {V pos,tip;double f,support,gap;};
Reading tick(Simulation& s,Jaw a,Jaw b,double span,int n){
 Jaw speed;for(int j=0;j<2;j++)speed.p[j]=(b.p[j]-a.p[j])*(1./span);
 Reading r;double h=span/n;
 for(int u=1;u<=n;u++){
  Jaw x;for(int j=0;j<2;j++)x.p[j]=a.p[j]+speed.p[j]*(h*u);
  r=s.step(x,speed,0,h);
 }return r;
}
int main(int argc,char** argv){
 std::ifstream in("mounts.dat");std::ofstream out("physics_branches.jsonl");
 out<<std::setprecision(10);Simulation base{};base.peak=25;base.d0=.001;
 in>>base.cube.p.x>>base.cube.p.y>>base.cube.p.z;
 Jaw prev;bool init=false;double t;int K,H;Jaw now;V recorded;double maxerr=0;int idx=0;
 while(in>>t>>K>>H>>now.p[0].x>>now.p[0].y>>now.p[0].z>>now.p[1].x>>now.p[1].y>>now.p[1].z>>recorded.x>>recorded.y>>recorded.z){
  for(auto& j:now.p)j.z+=30;
  if(!init){prev=now;init=true;}
  tick(base,prev,now,1./120,32000);maxerr=std::max(maxerr,len(base.cube.p-recorded));
  ++idx;
  if(!K){prev=now;continue;}
  bool longview=std::abs(t-18.7)<.001;int steps=longview?50:H;
  int count=longview?3:K;
  std::vector<std::vector<Point>> curves(count);
  #pragma omp parallel for schedule(dynamic)
  for(int k=0;k<count;k++){
   Simulation branch=base;Jaw last=now;
   auto smooth=[](double u){u=clamp(u,0.,1.);return u*u*u*(10+u*(-15+6*u));};
   V drift=((now.p[0]+now.p[1])-(prev.p[0]+prev.p[1]))*60;
   // Limit the local proposal speeds; kicks act on jaw commands, never on the object.
   if(len(drift)>90)drift=drift*(90/len(drift));
   double theta=6.283185307179586*(k-2)/std::max(1,count-2);
   V velocity=k==0?V{}:k==1?drift:drift*.65+V{26*std::cos(theta),17*std::sin(theta),18*std::cos(2*theta)};
   double aperture=k<2?0:18*std::sin(2*theta+.4);
   for(int step=1;step<=steps;step++){
    Reading r;
    for(int sub=1;sub<=12;sub++){
     double e=(step-1)*.1+sub/120.;Jaw dest=now;
     if(longview){
      double dx=k==0?0:38*smooth((e-.3)/1.25)+24*smooth((e-1.55)/.65);
      double dz=.8*smooth(e/.3)+100*smooth((e-2.2)/1.7)-(k==2?18*smooth((e-.3)/1.25):0);
      for(auto& p:dest.p){p.x+=dx;p.z+=dz;}
     }else{
      for(int j=0;j<2;j++){dest.p[j]=dest.p[j]+velocity*e;dest.p[j].y+=(j?1:-1)*aperture*e/2;}
     }
     r=tick(branch,last,dest,1./120,32000);last=dest;
    }
    curves[k].push_back({branch.cube.p,branch.jaw_pos[1],r.force,r.support,r.gap});
   }
  }
  out<<"{\"t\":"<<t<<",\"long\":"<<(longview?"true":"false")<<",\"initial\":["<<base.cube.p.x<<","<<base.cube.p.y<<","<<base.cube.p.z<<"],\"paths\":[";
  for(int k=0;k<count;k++){
   if(k)out<<',';out<<'[';for(int i=0;i<steps;i++){
    auto z=curves[k][i];if(i)out<<',';out<<'['<<z.pos.x<<','<<z.pos.y<<','<<z.pos.z<<','<<z.tip.x<<','<<z.tip.y<<','<<z.tip.z<<','<<z.f<<','<<z.support<<','<<z.gap<<']';
   }out<<']';
  }out<<"]}\n";out.flush();prev=now;
 }
 std::cerr<<"Replay max position discrepancy um: "<<maxerr<<"\n";return maxerr>.1?1:0;
}
