// Local rigid-body experiment. Length: um, force: nN, time: s.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using std::clamp;
struct V {double x=0,y=0,z=0;};
V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double len(V v){return std::sqrt(dot(v,v));}
struct Quat{
 double w=1,x=0,y=0,z=0;
 V rotate(V a)const {V q{x,y,z};return a+cross(q,cross(q,a)+a*w)*2;}
 V inverse(V a)const{return Quat{w,-x,-y,-z}.rotate(a);}
 void advance(V omega,double dt){
  V xyz{x,y,z};V d=omega*w+cross(omega,xyz);w-=.5*dt*dot(omega,xyz);
  x+=.5*dt*d.x;y+=.5*dt*d.y;z+=.5*dt*d.z;
  double k=1/std::sqrt(w*w+x*x+y*y+z*z);w*=k;x*=k;y*=k;z*=k;
 }
};
constexpr double half=25, radius=3.9, mass_kg=7870*125e-15;
constexpr double accel=1e-3/mass_kg, inertia_ratio=50.*50./6.;
struct Particle{V p,v,omega;Quat q;};
struct Wrench{V f,m;void add(V force,V lever){f=f+force;m=m+cross(lever,force);}};
struct Friction{
 V slip;
 V response(double gap,V n,V relative,double mu,double dt){
  if(gap>=0){slip={};return {};}
  double vn=dot(relative,n);V vt=relative-n*vn;
  double reaction=std::max(0.,-30000*gap-.14*vn);
  slip=slip-n*dot(slip,n)+vt*dt;
  V tangential=slip*(-9000)-vt*.025;double limit=mu*reaction,s=len(tangential);
  if(s>limit){tangential=tangential*(limit/s);slip=(tangential+vt*.025)*(-1./9000);}
  return n*reaction+tangential;
 }
};
// Smoothly taper the nonretarded near-field approximation between 10 and 20 nm.
double attraction(double gap,double peak,double d0){
 double g=std::max(0.,gap);
 if(g>=.020)return 0;
 double s=clamp((g-.010)/.010,0.,1.);
 double ratio=d0/(d0+g);
 return peak*ratio*ratio*(1-s*s*(3-2*s));
}
struct Jaw{V p[2];};
struct Reading{double gap=0,force=0,original_gap=-1,slide=-1,support=0,minz=1e9;V point,tip;};
struct Simulation{
 double twist[2]{}, patch_radius=.05;
 Particle cube; Friction friction[10];V original;bool tracked=false;
 V jaw_pos[2],jaw_vel[2];bool initialized=false;
 double peak,d0;
 Reading step(const Jaw& jaw,const Jaw& vel,double t,double dt){
  Reading r;Wrench total;total.f.z=-9.81e6/accel;
  if(!initialized){for(int i=0;i<2;i++)jaw_pos[i]=jaw.p[i]+V{0,0,-30};initialized=true;}
  for(int i=0;i<8;i++){
   V corner{(i&1)?half:-half,(i&2)?half:-half,(i&4)?half:-half};
   V a=cube.q.rotate(corner),world=cube.p+a;
   V velocity=cube.v+cross(cube.omega,a);r.minz=std::min(r.minz,world.z);
   // The finite 350 um platform in the native scene spans both stations.
   if(std::abs(world.x+75)>175 || std::abs(world.y)>175){friction[i].slip={};continue;}
   V f=friction[i].response(world.z,{0,0,1},velocity,.7,dt);
   r.support+=f.z;
   f.z-=attraction(world.z,.5,d0);total.add(f,a);
  }
  for(int i=0;i<2;i++){
   // A round asperity on the distal part of each jaw. Same offsets throughout.
   V center=jaw_pos[i];
   V local=cube.q.inverse(center-cube.p);
   V clipped{clamp(local.x,-half,half),clamp(local.y,-half,half),clamp(local.z,-half,half)};
   V a=cube.q.rotate(clipped),delta=center-(cube.p+a);
   double distance=len(delta);
   if(distance<1e-10)throw std::runtime_error("asperity centre inside cube");
   V outward=delta*(1/distance);double gap=distance-radius;
   V relative=cube.v+cross(cube.omega,a)-jaw_vel[i];
   V repulsion=friction[8+i].response(gap,outward*(-1),relative,.60,dt);
   double attraction_n=attraction(gap,i==1?peak:1.,d0);
   V contact_force=repulsion+outward*attraction_n;
   total.add(contact_force,a);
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

   // Force-limited tracking prevents a prescribed pose from pushing the
   // sphere through the cube in a jam. Parameters describe a local rig.
   V drive=(jaw.p[i]+V{0,0,-30}-center)*100+(vel.p[i]-jaw_vel[i])*.03;
   double drive_norm=len(drive);if(drive_norm>30)drive=drive*(30/drive_norm);
   V net=drive-contact_force;
   if(center.z<radius)net.z+=std::max(0.,30000*(radius-center.z)-.14*jaw_vel[i].z);
   jaw_vel[i]=jaw_vel[i]+net*(dt*accel*.5);jaw_pos[i]=center+jaw_vel[i]*dt;
   if(i==1){
    if(!tracked && gap<=0){original=clipped;tracked=true;}
    r.gap=gap;r.force=attraction_n;r.tip=center;
    if(tracked){
     r.point=cube.p+cube.q.rotate(original);
     r.original_gap=len(center-r.point)-radius;r.slide=len(original-clipped);
    }
   }
  }
  cube.v=cube.v+total.f*(accel*dt);cube.omega=cube.omega+total.m*(accel/inertia_ratio*dt);
  cube.p=cube.p+cube.v*dt;cube.q.advance(cube.omega,dt);
  if(!std::isfinite(cube.p.z)||cube.p.z < -1 ||len(cube.v)>2e6)throw std::runtime_error("unstable integration");
  return r;
 }
};

int main(int argc,char**argv){
 if(argc!=7){std::cerr<<"motion output substeps A_zJ d0_nm cut|direct\n";return 2;}
 std::ifstream in(argv[1]);if(!in)return 2;
 int sub=std::stoi(argv[3]);double A=std::stod(argv[4])*1e-21,d0=std::stod(argv[5])*1e-9;
 std::string protocol=argv[6]; bool direct=protocol=="direct"; if(sub<1 || d0<=0)return 2;
 Simulation sim{};sim.peak=A*2.5e-6/(6*d0*d0)*1e9;sim.d0=d0*1e6;
 sim.cube.p={-149.95640468,-1.71609508,25.00003188};
 std::vector<Jaw> frames;double t;Jaw raw;
 while(in>>t>>raw.p[0].x>>raw.p[0].y>>raw.p[0].z>>raw.p[1].x>>raw.p[1].y>>raw.p[1].z)frames.push_back(raw);
 if(frames.size()!=31080)return 3;
 const bool matched=protocol=="matchedslide"||protocol=="matchedlift";
 const bool upstream=protocol=="placedcut" || protocol=="placedlift" || protocol=="placedhorizontal" || matched;
 if(upstream){
  // Set the gripper landing point upstream of the observed slide, leaving
  // the scoring target fixed. No changes to object state or contact law.
  for(size_t k=0;k<frames.size();k++){
   double u=clamp(((k+1)/1200.-11.4)/3.7,0.,1.);
   double shift=-46.*u*u*u*(10+u*(-15+6*u));
   for(auto& p:frames[k].p)p.x+=shift;
  }
  if(!matched)protocol=protocol=="placedcut"?"floorcut":protocol=="placedlift"?"floorlift":"floa";
 }
 // Paired counterfactual branches at the onset of supported shear.
 // Both start from identical state. Smooth vertical retreat without shear.
 if(direct){
  int idx=int(20.2*1200)-1;Jaw start=frames[idx];
  for(int k=idx+1;k<(int)frames.size();k++){
   double u=clamp((k-idx)/(1200.*2.5),0.,1.);
   double dz=100*u*u*u*(10+u*(-15+6*u));
   frames[k]=start;for(auto& p:frames[k].p)p.z+=dz;
  }
 }
 if(protocol=="floorcut" || protocol=="floorlift" || protocol=="floa" || matched){
  const int idx=int(18.7*1200)-1;const Jaw start=frames[idx];
  auto smooth=[](double t){double u=clamp(t,0.,1.);return u*u*u*(10+u*(-15+6*u));};
  for(int k=idx+1;k<(int)frames.size();k++){
   double elapsed=(k-idx)/1200.;double dx=0,dz=.8*smooth(elapsed/.30);
   if(protocol=="floorcut" || matched){
    if(protocol!="matchedlift")dx=38*smooth((elapsed-.30)/1.25)+24*smooth((elapsed-1.55)/.65);
    if(protocol=="floorcut")dz-=18*smooth((elapsed-.30)/1.25);
    dz+=100*smooth((elapsed-2.2)/1.7);
   }else if(protocol=="floorlift")dz+=100*smooth((elapsed-.30)/1.7);
   else {dx=62*smooth((elapsed-.30)/1.9);dz+=100*smooth((elapsed-2.2)/1.7);}
   frames[k]=start;for(auto& p:frames[k].p){p.x+=dx;p.z+=dz;}
  }
 }
 std::ofstream out(argv[2]);out<<std::setprecision(12);
 std::ofstream events(std::string(argv[2])+".events");events<<std::setprecision(12)<<"t,strong,gap_um,force_nN,support_nN\n";
 std::ofstream zoom(std::string(argv[2])+".zoom");zoom<<std::setprecision(14)<<"t,gap_nm,force_nN,original_gap_nm,support_nN\n";
 bool previous_strong=false;
 out<<"t,x,y,z,qw,qx,qy,qz,gap_um,force_nN,original_gap_um,surface_slip_um,support_nN,min_z_um,patch_x,patch_y,patch_z,tip_x,tip_y,tip_z,vx,vy,vz,wx,wy,wz,left_x,left_y,left_z\n";
 double step=1./(1200.*sub);
 for(size_t k=0;k<frames.size();k++){
  Jaw previous=frames[k?k-1:0],v;
  for(int j=0;j<2;j++)v.p[j]=(frames[k].p[j]-previous.p[j])*1200;
  Reading r;for(int s=0;s<sub;s++){
   Jaw jaw;for(int j=0;j<2;j++)jaw.p[j]=previous.p[j]+v.p[j]*(step*(s+1));
   r=sim.step(jaw,v,(k+(s+1.)/sub)/1200,step);
   double now=(k+(s+1.)/sub)/1200;
   if(now>=21.710 && now<=21.714)zoom<<now<<','<<r.gap*1000<<','<<r.force<<','<<r.original_gap*1000<<','<<r.support<<'\n';
   bool strong=r.force>=.001;
   if(strong!=previous_strong){events<<(k+(s+1.)/sub)/1200<<','<<strong<<','<<r.gap<<','<<r.force<<','<<r.support<<'\n';previous_strong=strong;}
  }
  auto& c=sim.cube;
  out<<(k+1)/1200.<<','<<c.p.x<<','<<c.p.y<<','<<c.p.z<<','<<c.q.w<<','<<c.q.x<<','<<c.q.y<<','<<c.q.z<<','<<r.gap<<','<<r.force<<','<<r.original_gap<<','<<r.slide<<','<<r.support<<','<<r.minz<<','<<r.point.x<<','<<r.point.y<<','<<r.point.z<<','<<r.tip.x<<','<<r.tip.y<<','<<r.tip.z<<','<<c.v.x<<','<<c.v.y<<','<<c.v.z<<','<<c.omega.x<<','<<c.omega.y<<','<<c.omega.z<<','<<sim.jaw_pos[0].x<<','<<sim.jaw_pos[0].y<<','<<sim.jaw_pos[0].z<<'\n';
 }
}
