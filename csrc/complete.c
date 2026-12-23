/* The complete machine, step for step the transition function of fracturing/complete.py.

   Main track: S blocks of r = 2^k copies. Cart track: w = 2k+1+2sb register bits of R1 copies each, one empty cell between neighbouring groups.
   Registers: place p in the block (k bits), count c of ones (k+1 bits), block number b and simulated head h (sb bits each, stored in alternation).
   Both tracks hold random bits at the beginning. The control writes the cart, makes one sweep that only writes blanks, then the working sweeps, and, after
   the simulated machine has halted, one output sweep in which it reports every decoded bit. The output sweep uses the same registers as every other sweep.
   One step accesses at most one cell of one track; an access writes a bit, and the bit just read is written back if nothing else is to be written.
   No variable of this program carries data between two passes except those that belong to the control state: q, dir, the phase, the new bit nb, the
   displacement hd of the simulated head and the overflow flag wr_. The registers are read from the cart in every pass, by majority over decayed copies.

   Steps of one pass with displacement dl: 1 + 2 w R1 + (w-1)(R1-dl) + (w-1)(R1+1), the step on the main track included. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static uint64_t z;static inline double un(void){z^=z>>12;z^=z<<25;z^=z>>27;return ((z*2685821657736338717ULL)>>11)*0x1.0p-53;}
#define NT (1<<20)
static double tb[NT];static double hb;static int64_t t,acc;
static inline double rho(int64_t h){return h<NT?tb[h]:exp(-hb*log1p((double)h));}
typedef struct{int8_t x;int64_t t;}cell;
static cell*M,*K;static int64_t X,NN;static int R1,W,k,sb;
static int over,maj,eq,wrap,lost;
/* optional logs: every access as (step, track, cell, bit read, bit written), and every majority decision as (class, true bit, age of the first copy, increment of the age, number) */
typedef struct{int64_t a,b,c,d,e;}row;static row*Al,*Dl;static int64_t na,ca_,nd,cd_;
static inline void al(int tr,int64_t x,int rb,int wb){if(Al&&na<ca_)Al[na++]=(row){t,tr,x,rb,wb};}
static void dl_(int cl,int v,int64_t a0,int64_t d){for(int64_t i=nd-1;i>=0&&i>=nd-400;i--)if(Dl[i].a==cl&&Dl[i].b==v&&Dl[i].c==a0&&Dl[i].d==d){Dl[i].e++;return;}if(nd<cd_)Dl[nd++]=(row){cl,v,a0,d,1};}
static inline int rd(cell*c,int tr,int64_t x){acc++;int b=un()<.5*(1+rho(t-c->t))?c->x:1-c->x;c->x=b;c->t=t;al(tr,x,b,b);return b;}
static inline void wr(cell*c,int v,int tr,int64_t x){acc++;c->x=v;c->t=t;al(tr,x,-1,v);}
enum{FOLLOW=2};                                                           /* request: the block number takes the overflow of the place in the same pass */
/* One round: the caller has made the access to the main track in step t. Then one pass over the cart, group after group from left to right: decode, update, rewrite displaced by dl. */
static void cart(int dl,int pinc,int cinc,int crst,int bd,int hd){
  int ca=pinc,cc=cinc,cb=bd!=0&&bd!=FOLLOW,ch=hd!=0,low=0,top=0,sec=0,e=1,lb=0;int64_t a=X+1;
  for(int j=0;j<W;j++,a+=R1+1){int m=0;
    if(Dl)dl_(j<k?0:j<2*k+1?1:2+(j-2*k-1)%2,K[a].x,t+1-K[a].t,(t+2-K[a+1].t)-(t+1-K[a].t));
    for(int i=0;i<R1;i++){t++;m+=rd(K+a+i,1,a+i);}int v=2*m>R1,y;
    if(j==k&&bd==FOLLOW)cb=ca;
    if(j<k){y=v^ca;ca&=v;}
    else if(j<2*k+1){y=crst?0:v^cc;cc=crst?0:cc&v;int q=j-k;if(q<k-1)low|=y;else if(q==k-1)sec=y;else top=y;}
    else if((j-2*k-1)%2==0){y=v^cb;cb&=bd>0?v:!v;lb=y;}
    else{y=v^ch;ch&=hd>0?v:!v;e&=y==lb;}
    for(int i=R1-1;i>=0;i--){t++;wr(K+a+dl+i,y,1,a+dl+i);}
    if(j<W-1)t+=R1-dl;}
  t+=(int64_t)(W-1)*(R1+1);over=ca;maj=top||(sec&&low);eq=e;wrap=cb;X+=dl;if(X<-1||X>NN)lost=1;}        /* corrupted registers can drive the head off the tape */
#define IN (X>=0&&X<N)
/* tab[state][symbol] = write, move, next (negative = halt). halt: 1 the output sweep is complete, 2 the head left the tape, 0 the sweeps ran out.
   out receives the bits that the machine reports, nout their number, *n_ the number of simulated steps. */
void complete(int k_,int sb_,int r1,double beta,const int32_t*tab,int start,int64_t maxsweep,uint64_t sd,int32_t*out,int64_t*nout,int64_t*n_,double*steps,double*access,int32_t*halt,double*startsteps,
              row*alog,int64_t acap,int64_t*an,row*dlog,int64_t dcap,int64_t*dn){
  k=k_;sb=sb_;R1=r1;hb=beta;z=sd|1;t=acc=0;Al=alog;ca_=acap;na=0;Dl=dlog;cd_=dcap;nd=0;for(int64_t i=0;i<NT;i++)tb[i]=exp(-hb*log1p((double)i));
  int64_t r=1LL<<k,S=1LL<<sb,N=S*r;W=2*k+1+2*sb;int64_t cw=(int64_t)W*(R1+1);
  cell*m0=calloc(N+4,sizeof(cell)),*k0=calloc(N+cw+8,sizeof(cell));M=m0+2;K=k0+2;X=0;NN=N;lost=0;
  for(int64_t i=0;i<N+4;i++)m0[i].x=un()<.5;for(int64_t i=0;i<N+cw+8;i++)k0[i].x=un()<.5;
  t=1;                                                                    /* one step to the right: the cart begins one cell to the right of the main cell */
  for(int j=0;j<W;j++){int v=j>2*k&&(j-2*k-1)%2==1?(start>>((j-2*k-1)/2))&1:0;for(int i=0;i<R1;i++){int64_t x=1+(int64_t)j*(R1+1)+i;t++;wr(K+x,v,1,x);}if(j<W-1)t++;}
  t+=cw;                                                                  /* back to cell 0; the start of the cart takes 2 w (R1+1) steps */
  do{t++;if(IN)wr(M+X,0,0,X);cart(1,1,0,0,FOLLOW,0);}while(!wrap&&!lost);         /* the sweep that only writes */
  if(!lost){t++;cart(-1,0,0,0,-1,0);}*startsteps=(double)t;
  int q=0,dir=-1;int64_t n=0,no=0;*halt=0;
  for(int64_t sw=0;sw<maxsweep&&!*halt&&!lost;sw++){
    for(int64_t g=0;g<=4*S;g++){int hd=0,first=1,wr_=0;
      if(Dl&&IN)dl_(4,M[X].x,t+1-M[X].t,r>1&&X+dir>=0&&X+dir<N?(int64_t)(1+2*(int64_t)W*R1+(int64_t)(W-1)*(2*R1+1-dir))+M[X].t-M[X+dir].t:0);
      do{t++;int v=IN?rd(M+X,0,X):0;cart(dir,1,v,0,0,0);}while(!over&&!lost);        /* reading phase: read the block and count the ones */
      if(lost)break;int nb=maj;
      if(q==-2){if(no<S)out[dir>0?no:S-1-no]=maj;no++;}                              /* output sweep: report the decoded bit */
      else if(eq&&q>=0){const int32_t*e=tab+3*(2*q+maj);nb=e[0];n++;if(e[2]<0)q=-1;else{q=e[2];hd=e[1];}}   /* the simulated step */
      do{t++;cart(-dir,1,0,first,first?dir:0,first?hd:0);if(first)wr_=wrap;first=0;}while(!over&&!lost);    /* return phase; its first pass clears the count and advances block number and head */
      if(lost)break;
      do{t++;if(IN)wr(M+X,nb,0,X);cart(dir,1,0,0,0,0);}while(!over&&!lost);          /* writing phase */
      if(wr_||lost)break;}
    if(lost)break;
    if(q==-2){*halt=1;break;}
    t++;cart(-dir,0,0,0,-dir,0);dir=-dir;if(q==-1)q=-2;}                             /* turning pass */
  if(lost)*halt=2;*nout=no;*n_=n;*an=na;*dn=nd;*steps=(double)t;*access=(double)acc;free(m0);free(k0);}
