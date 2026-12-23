/* A counter that is kept on the forgetting tape itself. The head walks over n data cells and counts the ones; the counter travels with it as a cart
   of w bits with r copies each on a second track. The control keeps one majority count (at most r), the position in the cart, a decoded bit and a carry.
   A step visits one cell and rewrites it. The age of a cell is the number of steps since its last visit. A block is always decoded before it is
   passed, and the decoded bit is written on the way back and on the way forward, so noise enters once between two restorations. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static uint64_t z;static double un(void){z^=z>>12;z^=z<<25;z^=z>>27;return ((z*2685821657736338717ULL)>>11)*0x1.0p-53;}
static int8_t*c;static int64_t*t0;static int64_t t;static double hb;
static int rd(int64_t i){t++;double k=exp(-hb*log1p((double)(t-t0[i])));int x=un()<.5*(1+k)?c[i]:1-c[i];c[i]=x;t0[i]=t;return x;}
static void wr(int64_t i,int x){t++;c[i]=x;t0[i]=t;}
/* returns the final count; steps receives the number of head steps */
int64_t cart(int n,const int8_t*data,int w,int r,double beta,uint64_t sd,double*steps){
  int64_t W=(int64_t)w*r,N=n+W+4;c=calloc(N,1);t0=calloc(N,8);t=0;hb=beta;z=sd|1;int64_t val=0;
  for(int64_t i=0;i<W;i++)wr(i,0);
  for(int64_t j=0;j<n;j++){
    if(j)for(int b=w-1;b>=0;b--){int64_t a=j+(int64_t)b*r;int m=0;for(int i=r-1;i>=0;i--)m+=rd(a+i);int x=2*m>r;for(int i=1;i<r;i++)wr(a+i,x);for(int i=r-2;i>=0;i--)wr(a+i,x);}
    else for(int64_t i=W-2;i>=0;i--)wr(i,0);
    int carry=data[j];
    for(int b=0;b<w;b++){int64_t a=j+(int64_t)b*r;int m=0;for(int i=1;i<r;i++)m+=rd(a+i);int x=2*m>r-1,y=x^carry;carry&=x;for(int i=r-2;i>=1;i--)wr(a+i,y);for(int i=2;i<=r;i++)wr(a+i,y);}}
  for(int b=w-1;b>=0;b--){int64_t a=n+(int64_t)b*r;int m=0;for(int i=r-1;i>=0;i--)m+=rd(a+i);val|=(int64_t)(2*m>r)<<b;}
  *steps=(double)t;free(c);free(t0);return val;}
