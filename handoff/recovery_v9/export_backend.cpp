// Serialization extension only; original contact and advance code are included unchanged.
#include "/root/blockdata/qawm-video-v225/backend.cpp"
#include <cstring>
extern "C" int state_size(){return 75;}
extern "C" int export_state(void* ctx,double* out){
 auto& l=*static_cast<Live*>(ctx);auto& s=l.sim;int n=0;
 auto scalar=[&](double v){out[n++]=v;};auto vec=[&](V v){scalar(v.x);scalar(v.y);scalar(v.z);};
 for(double v:s.twist)scalar(v);scalar(s.patch_radius);
 vec(s.cube.p);vec(s.cube.v);vec(s.cube.omega);scalar(s.cube.q.w);scalar(s.cube.q.x);scalar(s.cube.q.y);scalar(s.cube.q.z);
 for(auto& f:s.friction)vec(f.slip);vec(s.original);scalar(s.tracked);
 for(auto v:s.jaw_pos)vec(v);for(auto v:s.jaw_vel)vec(v);scalar(s.initialized);scalar(s.peak);scalar(s.d0);
 for(auto v:l.previous.p)vec(v);scalar(l.tick);scalar(l.initialized);scalar(l.strong);scalar(l.release);return n;
}
extern "C" int import_state(void* ctx,const double* in,int size){
 if(size!=75)return -1;auto& l=*static_cast<Live*>(ctx);auto& s=l.sim;int n=0;
 auto scalar=[&](){return in[n++];};auto vec=[&](){return V{scalar(),scalar(),scalar()};};
 for(auto& v:s.twist)v=scalar();s.patch_radius=scalar();s.cube.p=vec();s.cube.v=vec();s.cube.omega=vec();
 s.cube.q={scalar(),scalar(),scalar(),scalar()};for(auto& f:s.friction)f.slip=vec();s.original=vec();s.tracked=scalar()!=0;
 for(auto& v:s.jaw_pos)v=vec();for(auto& v:s.jaw_vel)v=vec();s.initialized=scalar()!=0;s.peak=scalar();s.d0=scalar();
 for(auto& v:l.previous.p)v=vec();l.tick=static_cast<long>(scalar());l.initialized=scalar()!=0;l.strong=scalar()!=0;l.release=scalar();return n;
}
