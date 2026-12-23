/* Cell-level simulation of the sweeping memory under a biased silent loss: a lost bit is replaced by a one with probability nu and by a zero otherwise.
   The decoder answers one if more than r nu copies show a one. The path of the head is that of sweep.c: read r copies, go back r steps, write r copies. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static uint64_t z;static inline double un(void){z^=z>>12;z^=z<<25;z^=z>>27;return ((z*2685821657736338717ULL)>>11)*0x1.0p-53;}
/* Returns the number of runs in which every decoding was right; wrong counts the wrong decodings of a stored zero and of a stored one, total the decodings of each. */
int64_t biased(double nu,int64_t S,int64_t r,double beta,int64_t sweeps,int64_t runs,uint64_t sd,int64_t*wrong,int64_t*total){
  int64_t N=S*r,NT=8*N+16,good=0;double*tb=malloc(NT*sizeof(double));for(int64_t h=0;h<NT;h++)tb[h]=exp(-beta*log1p((double)h));
  int8_t*x=malloc(N);int64_t*w=malloc(N*8);z=sd*0x9e3779b97f4a7c15ULL|1;for(int i=0;i<20;i++)un();wrong[0]=wrong[1]=total[0]=total[1]=0;
  for(int64_t q=0;q<runs;q++){int64_t t=0,bad=0;
    for(int64_t s=0;s<S;s++){int8_t b=un()<.5;for(int64_t i=0;i<r;i++){w[s*r+i]=++t;x[s*r+i]=b;}}
    int dir=-1;
    for(int64_t k=0;k<sweeps;k++,dir=-dir)for(int64_t g=0;g<S;g++){
      int64_t s=dir>0?g:S-1-g,a=dir>0?s*r:s*r+r-1,m=0;int8_t b0=x[a],b;
      for(int64_t i=0;i<r;i++){int64_t p=a+dir*i,h=++t-w[p];m+=un()<tb[h]?x[p]:un()<nu;}
      b=(double)m>nu*(double)r;bad+=b!=b0;wrong[b0]+=b!=b0;total[b0]++;t+=r;for(int64_t i=0;i<r;i++){w[a+dir*i]=++t;x[a+dir*i]=b;}}
    good+=!bad;}
  free(tb);free(x);free(w);return good;}
