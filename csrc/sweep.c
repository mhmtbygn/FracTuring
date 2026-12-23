/* Cell-level simulation of the sweeping memory for three kinds of loss (0 silent, 1 erasure, 2 one-sided decay 1 -> 0).
   S random bits, each in a block of r cells. The head first writes all blocks from left to right and then sweeps from end to end. In each block it reads
   the r copies, goes back r steps without touching them and writes the decoded bit forwards. Every cell carries its own bit and time of writing, and every
   read draws the loss of that cell at its own age. A decoding is wrong if it differs from the bit that was written last. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static uint64_t z;static inline double un(void){z^=z>>12;z^=z<<25;z^=z>>27;return ((z*2685821657736338717ULL)>>11)*0x1.0p-53;}
/* optional record of the evidence of every decoding (S * sweeps * runs entries): votes for the stored bit minus votes against it (silent), copies seen to be
   kept (erasure), ones seen (one-sided loss, stored one) or -1 (one-sided loss, stored zero, which no loss can change) */
static int32_t*ev;void record(int32_t*p){ev=p;}
/* ages (2 S r entries, or NULL) receives the age of every copy at the first and at the second sweep, ordered by the time of reading. Returns the number of runs in which every decoding was right. */
int64_t sweep(int kind,int64_t S,int64_t r,double beta,int64_t sweeps,int64_t runs,uint64_t sd,int64_t*ages,int64_t*wrong,double*steps){
  int64_t N=S*r,NT=8*N+16,good=0;double*tb=malloc(NT*sizeof(double));for(int64_t h=0;h<NT;h++)tb[h]=exp(-beta*log1p((double)h));
  int8_t*x=malloc(N);int64_t*w=malloc(N*8);z=sd*0x9e3779b97f4a7c15ULL|1;for(int i=0;i<20;i++)un();*wrong=0;*steps=0;
  for(int64_t q=0;q<runs;q++){int64_t t=0,bad=0;
    for(int64_t s=0;s<S;s++){int8_t b=un()<.5;for(int64_t i=0;i<r;i++){w[s*r+i]=++t;x[s*r+i]=b;}}
    int dir=-1;
    for(int64_t k=0;k<sweeps;k++,dir=-dir)for(int64_t g=0;g<S;g++){
      int64_t s=dir>0?g:S-1-g,a=dir>0?s*r:s*r+r-1,m=0;int8_t b0=x[a],b;
      for(int64_t i=0;i<r;i++){int64_t p=a+dir*i,h=++t-w[p];double u=un();if(ages&&!q&&k<2)ages[k*N+g*r+i]=h;
        if(kind==0)m+=u<.5*(1+tb[h])?x[p]:1-x[p];else if(kind==1)m+=u<tb[h];else m+=x[p]&&u<tb[h];}
      if(kind==0)b=2*m>r;else if(kind==1)b=m?b0:un()<.5;else b=m>0;
      if(ev)*ev++=kind==0?(int32_t)(b0?2*m-r:r-2*m):kind==1?(int32_t)m:b0?(int32_t)m:-1;
      bad+=b!=b0;t+=r;for(int64_t i=0;i<r;i++){w[a+dir*i]=++t;x[a+dir*i]=b;}}
    good+=!bad;*wrong+=bad;*steps+=t;}
  free(tb);free(x);free(w);return good;}
