// C ABI for a live scene-extension tick. The v219 core has no scene IO.
#define main v219_standalone_entry
#include "contact.cpp"
#undef main
struct Live { Simulation sim{}; Jaw previous{}; long tick=0; bool initialized=false, strong=false; double release=-1; };
extern "C" void* init(const double* position,const double* jaws){
 auto* l=new Live;l->sim.peak=25;l->sim.d0=.001;
 l->sim.cube.p={position[0],position[1],position[2]};
 for(int j=0;j<2;j++)l->previous.p[j]={jaws[3*j],jaws[3*j+1],jaws[3*j+2]+30};
 return l;
}
extern "C" int advance(void* ctx,const double* raw,double* out){
 auto& l=*static_cast<Live*>(ctx);Jaw end,velocity;
 for(int j=0;j<2;j++){
  end.p[j]={raw[3*j],raw[3*j+1],raw[3*j+2]+30};
  velocity.p[j]=(end.p[j]-l.previous.p[j])*120.;
 }
 constexpr int count=32000;constexpr double h=1./(120.*count);
 Reading r;
 try{
  for(int s=1;s<=count;s++){
   Jaw sample;for(int j=0;j<2;j++)sample.p[j]=l.previous.p[j]+velocity.p[j]*(s*h);
   double t=l.tick/120.+s*h;r=l.sim.step(sample,velocity,t,h);
   bool active=r.force>=.001;
   if(l.strong&&!active)l.release=t;
   l.strong=active;
  }
 }catch(const std::exception&){return 1;}
 l.previous=end;l.tick++;
 auto& p=l.sim.cube;auto left=l.sim.jaw_pos[0],right=l.sim.jaw_pos[1];
 double values[]={p.p.x,p.p.y,p.p.z,p.q.w,p.q.x,p.q.y,p.q.z,p.v.x,p.v.y,p.v.z,p.omega.x,p.omega.y,p.omega.z,
  left.x,left.y,left.z,right.x,right.y,right.z,r.gap,r.force,r.original_gap,r.slide,r.support,r.minz,
  r.point.x,r.point.y,r.point.z,l.release,l.sim.tracked?1.:0.};
 std::copy(std::begin(values),std::end(values),out);return 0;
}
extern "C" void finish(void* ctx){delete static_cast<Live*>(ctx);}
