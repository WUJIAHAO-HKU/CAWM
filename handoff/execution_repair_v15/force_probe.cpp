#define main unused_contact_main
#include "/root/blockdata/qawm-task2-vdw-eval-v226/contact.cpp"
#undef main
extern "C" double probe(double g,double p,double d){return attraction(g,p,d);}
