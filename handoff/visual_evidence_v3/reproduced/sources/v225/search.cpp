// Sample controls, integrate each local future, score it, integrate the weighted
// action sequence once more. Distances are um and time is seconds.
#define main v219_entry
#include "contact.cpp"
#undef main
#include <random>
#include <omp.h>
using U=std::array<double,4>; // xyz velocity and half-opening velocity
struct Step{V p,tool;Quat q;double force,support;};
struct Path{std::vector<Step> states;bool valid=true;double value=0;};
Reading advance(Simulation& s,Jaw a,Jaw b,double dt,int steps){
 Jaw v;for(int j=0;j<2;j++)v.p[j]=(b.p[j]-a.p[j])*(1./dt);
 Reading r;double h=dt/steps;
 for(int i=1;i<=steps;i++){Jaw g;for(int j=0;j<2;j++)g.p[j]=a.p[j]+v.p[j]*(h*i);r=s.step(g,v,0,h);}
 return r;
}
std::vector<U> proposal(int k,int H,V drift,double t,int idx){
 std::mt19937 rng(222000+idx*107+k);std::normal_distribution<double> gauss;
 std::vector<U> actions;U noise{};double theta=6.28318530718*(k+.35)/16.;
 U bias{45*std::cos(theta),41*std::sin(theta),35*std::cos(2*theta),11*std::sin(2*theta+.4)};
 if(t>=18.7 && t<22.5 && k==1)bias={38,0,-18,0};
 for(int n=0;n<H;n++){
  U u{drift.x*.70,drift.y*.70,drift.z*.70,0};
  for(int j=0;j<4;j++){
   noise[j]=.64*noise[j]+(j==3?7.:20.)*gauss(rng);
   if(k)u[j]+=bias[j]+noise[j];u[j]=clamp(u[j],j==3?-30.:-100.,j==3?30.:100.);
  }
  actions.push_back(u);
 }return actions;
}
Path evaluate(const Simulation& start,Jaw now,const std::vector<U>& act,double t){
 Path p;Simulation sim=start;Jaw prev=now;double discount=1;
 try{
  for(U u:act){
   Jaw next=prev;for(int j=0;j<2;j++)next.p[j]=prev.p[j]+V{u[0],u[1]+(j?1:-1)*u[3],u[2]}*.1;
   if(next.p[1].y-next.p[0].y<33 || next.p[1].y-next.p[0].y>180)p.valid=false;
   Reading r=advance(sim,prev,next,.1,384000);prev=next;
   V tool=(sim.jaw_pos[0]+sim.jaw_pos[1])*.5;V c=sim.cube.p;
   if(std::min(next.p[0].z,next.p[1].z)-30<3.8 || r.minz<-.2 || std::abs(c.x+75)>175 || std::abs(c.y)>175)p.valid=false;
   // Distance to the marked interior. All interior positions have zero XY cost.
   double dist=std::hypot(std::max(0.,std::abs(c.x)-32.),std::max(0.,std::abs(c.y)-32.)),loss=0;
   if(t<9.6)loss=len(tool-c)+.12*std::abs(next.p[1].y-next.p[0].y-56);
   else if(t<11.4)loss=std::abs(c.z-60)+.25*len(tool-c);
   else if(t<15.1)loss=dist+.4*std::abs(c.z-60);
   else if(t<18.7)loss=dist*.35+2*std::abs(c.z-25);
   else loss=dist*.55+2*std::abs(c.z-25)+.25*r.force+(r.support<.01?8:0);
   p.value-=discount*(loss+.0001*(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]));discount*=.97;
   p.states.push_back({c,tool,sim.cube.q,r.force,r.support});
  }
 }catch(const std::exception&){p.valid=false;}
 return p;
}
void pathjson(std::ostream& f,const Path& p){
 f<<"{\"valid\":"<<(p.valid?"true":"false")<<",\"score\":"<<p.value<<",\"steps\":[";
 for(size_t i=0;i<p.states.size();i++){auto s=p.states[i];if(i)f<<',';
 f<<'['<<s.p.x<<','<<s.p.y<<','<<s.p.z<<','<<s.tool.x<<','<<s.tool.y<<','<<s.tool.z<<','<<s.q.w<<','<<s.q.x<<','<<s.q.y<<','<<s.q.z<<','<<s.force<<','<<s.support<<']';}
 f<<"]}";
}
int main(){
 std::ifstream in("mounts.dat");std::ofstream out("search.jsonl");out<<std::setprecision(10);
 Simulation sim{};sim.peak=25;sim.d0=.001;in>>sim.cube.p.x>>sim.cube.p.y>>sim.cube.p.z;
 Jaw prev,now;V actual;double t,maxerr=0;int k,h,idx=0;
 while(in>>t>>k>>h>>now.p[0].x>>now.p[0].y>>now.p[0].z>>now.p[1].x>>now.p[1].y>>now.p[1].z>>actual.x>>actual.y>>actual.z){
  for(V& j:now.p)j.z+=30;if(idx++==0)prev=now;
  advance(sim,prev,now,1./120,32000);maxerr=std::max(maxerr,len(sim.cube.p-actual));
  if(k>0){
   V v=((now.p[0]+now.p[1])-(prev.p[0]+prev.p[1]))*60;
   double l=len(v);if(l>90)v=v*(90/l);
   std::vector<Path> paths(k);std::vector<std::vector<U>> actions(k);
   #pragma omp parallel for schedule(dynamic)
   for(int i=0;i<k;i++){actions[i]=proposal(i,h,v,t/1.5,idx);paths[i]=evaluate(sim,now,actions[i],t/1.5);}
   int best=-1;for(int i=0;i<k;i++)if(paths[i].valid&&(best<0||paths[i].value>paths[best].value))best=i;
   out<<"{\"t\":"<<t<<",\"H\":"<<h<<",\"K\":"<<k<<",\"best\":"<<best<<",\"initial\":["<<sim.cube.p.x<<','<<sim.cube.p.y<<','<<sim.cube.p.z<<"],\"tool\":[";
   V tool=(sim.jaw_pos[0]+sim.jaw_pos[1])*.5;
   out<<tool.x<<','<<tool.y<<','<<tool.z<<"],\"paths\":[";
   for(int i=0;i<k;i++){if(i)out<<',';pathjson(out,paths[i]);}out<<"],\"mean\":";
   if(best<0)out<<"null";
   else{
    std::vector<U> mean(h,U{});double sum=0;
    for(int i=0;i<k;i++)if(paths[i].valid){double w=std::exp((paths[i].value-paths[best].value)/(4.*h));
     sum+=w;for(int n=0;n<h;n++)for(int a=0;a<4;a++)mean[n][a]+=w*actions[i][n][a];}
    for(auto &u:mean)for(auto& a:u)a/=sum;
    pathjson(out,evaluate(sim,now,mean,t/1.5));
   }out<<"}\n";out.flush();
  }prev=now;
 }
 std::cerr<<"Max replay discrepancy (um): "<<maxerr<<"\n";return maxerr>.1?1:0;
}
