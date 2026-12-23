/* Exact information between past and future of a small machine, by a depth-first walk over all future records.

   All past configurations with the same control state at the cut are carried along together: w[c] is the joint probability of configuration c and of the
   future record so far. The record holds states, inputs, bits and moves, so the path is the same for all of them. By the chain rule the information is the
   sum, over all nodes of the walk, of the information that the next bit gives about the configuration. Only the first read of a cell that was written before
   the cut contributes. Configurations that agree in all such cells within reach have the same future from then on, and their probabilities are added.
   A branch ends when one configuration is left. The merging is exact: each cell takes five bits of a 128-bit key.
   Record of a step and action tables are those of experiments/e7_exact_cut.py: acc[q][u], move/write/nxt[q][u][b]. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define D 12                                                                /* largest distance that is kept on each side */
typedef unsigned __int128 key;
static const int32_t*ac,*mv,*wt,*nx;static double sum,rh[256];static int T2;static int64_t nodes;
static int16_t tw[2*D+1];static int8_t bw[2*D+1];
static key mask(int x,int left){key m=0;for(int y=x-left+1;y<=x+left-1;y++)if(y>=-D&&y<=D&&!tw[y+D])m|=(key)31<<5*(y+D);return m;}
static int merge(int n,const key*k,const double*w,key m,key*K,double*W){
  int z=4,o=0;while(z<2*n)z*=2;int32_t*h=(int32_t*)malloc(z*sizeof(int32_t));memset(h,255,z*sizeof(int32_t));
  for(int c=0;c<n;c++){if(w[c]<=0)continue;key a=k[c]&m;uint64_t g=((uint64_t)a*0x9E3779B97F4A7C15ull)^((uint64_t)(a>>64)*0xC2B2AE3D27D4EB4Full);g^=g>>29;int i=(int)(g&(uint64_t)(z-1));
    while(h[i]>=0&&K[h[i]]!=a)i=(i+1)&(z-1);if(h[i]<0){h[i]=o;K[o]=a;W[o++]=w[c];}else W[h[i]]+=w[c];}
  free(h);return o;}
static void walk(int s,int q,int x,int n0,const key*k0,const double*w0){
  int left=T2-s;if(!left)return;key*k=(key*)malloc(n0*sizeof(key));double*w=(double*)malloc(2*n0*sizeof(double)),*v=w+n0;int n=merge(n0,k0,w0,mask(x,left),k,w);nodes++;
  if(n>1)for(int u=0;u<2;u++){
    if(!ac[2*q+u]){int i=4*q+2*u;for(int c=0;c<n;c++)v[c]=.5*w[c];walk(s+1,nx[i],x+mv[i],n,k,v);continue;}
    int j=x+D;int16_t t0=tw[j];int8_t b0=bw[j];double all=0;if(!t0)for(int c=0;c<n;c++)all+=.5*w[c];
    for(int b=0;b<2;b++){int i=4*q+2*u+b;double tot=0;
      if(t0){double r=rh[s+1-(t0-1)],f=.25*(1+(b==b0?r:-r));if(f<=0)continue;for(int c=0;c<n;c++)v[c]=f*w[c];}
      else{for(int c=0;c<n;c++){int e=(int)(k[c]>>5*j)&31;double r=e?rh[(e-1)/2+s+1]:0,f=.5*(1+(e&&b==((e-1)&1)?r:-r));v[c]=.5*w[c]*f;tot+=v[c];if(v[c]>0)sum+=v[c]*log2(f);}
        if(tot<=0)continue;sum-=tot*log2(tot/all);}
      tw[j]=(int16_t)(s+2);bw[j]=(int8_t)wt[i];walk(s+1,nx[i],x+mv[i],n,k,v);tw[j]=t0;bw[j]=b0;}}
  free(k);free(w);}
/* one group of configurations with the same state q; bit and age (time since the last access, at most 14, or -1 if never accessed) are nc x (2D+1) tables */
double cut(int q,int nc,const double*p,const int8_t*b,const int16_t*a,int T2_,double beta,const int32_t*acc,const int32_t*move,const int32_t*write,const int32_t*nxt,int64_t*visited){
  T2=T2_;ac=acc;mv=move;wt=write;nx=nxt;sum=0;nodes=0;memset(tw,0,sizeof tw);for(int h=0;h<256;h++)rh[h]=exp(-beta*log1p((double)h));
  key*k=(key*)malloc(nc*sizeof(key));for(int c=0;c<nc;c++){k[c]=0;for(int j=0;j<2*D+1;j++){int g=a[c*(2*D+1)+j];if(g>14){free(k);return NAN;}if(g>=0)k[c]|=(key)(2*g+b[c*(2*D+1)+j]+1)<<5*j;}}
  walk(0,q,0,nc,k,p);free(k);double P=0;for(int c=0;c<nc;c++)P+=p[c];sum-=P*log2(P);                      /* the record begins with the state */
  *visited=nodes;return sum;}
