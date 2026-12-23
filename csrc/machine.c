/* A Turing machine whose tape lives in a forgetting memory unit (see fracturing/memory.py for the design). */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
static uint64_t s[4];
static uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t nx(void){uint64_t r=rl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return r;}
static double un(void){return (nx()>>11)*0x1.0p-53;}
static void seed(uint64_t z){for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t x=z;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;s[i]=x^(x>>31);}}
typedef struct {int K,v,w,fr,n;const int32_t*lg;double *r,*G,*pe;int64_t **c;double **t0;double t;int64_t bad,*hits;} M;
/* a read visits every copy twice (decode, then restore), a write once; the program owns every second port step */
static int64_t rd(M*m,int k,int64_t i){
  m->t+=4*m->w*m->r[k];double n=floor((m->t-m->t0[k][i])/m->G[k])+1;double pf=.5*(1-exp(n*log1p(-2*m->pe[k])));   /* parity of n independent flips */
  int64_t x=m->c[k][i];
  if(pf>0&&un()<-expm1(m->w*log1p(-pf))){int64_t f=0;while(!f)for(int b=0;b<m->w;b++)if(un()<pf)f|=1LL<<b;x^=f;m->bad++;}
  m->c[k][i]=x;m->t0[k][i]=m->t;return x;}
static void wr(M*m,int k,int64_t i,int64_t x){m->t+=2*m->w*m->r[k];m->c[k][i]=x;m->t0[k][i]=m->t;}
#define VAL(x) (((x)>>(v+K))&1)
#define DIR(x) (((x)>>(v+K+1))&1)
#define ADR(x) (((x)>>v)&((1LL<<K)-1))
#define SL(a,k) ((a)&((1LL<<m->lg[k])-1))
/* levels 0..n-1 have 2^lg[k] words; the last one holds every address, the others are direct mapped, inclusive and written back on eviction */
static int64_t get(M*m,int64_t a){
  int K=m->K,v=m->v,k;int64_t x,mv=(1LL<<v)-1;if(!m->fr){m->hits[m->n-1]++;return rd(m,m->n-1,a)&mv;}
  for(k=0;;k++){x=rd(m,k,SL(a,k));if((VAL(x)&&ADR(x)==a)||k==m->n-1)break;}
  m->hits[k]++;int64_t u=x&mv;
  for(int j=0;j<k;j++){int64_t i=SL(a,j),y=rd(m,j,i),b=ADR(y);if(VAL(y)&&DIR(y)&&b!=a)wr(m,j+1,SL(b,j+1),y);wr(m,j,i,u|a<<v|1LL<<(v+K));}
  return u;}
static void put(M*m,int64_t a,int64_t u){int K=m->K,v=m->v;if(!m->fr){wr(m,m->n-1,a,u);return;}get(m,a);wr(m,0,0+SL(a,0),u|a<<v|1LL<<(v+K)|1LL<<(v+K+1));}
static void init(M*m){m->c=calloc(m->n,sizeof*m->c);m->t0=calloc(m->n,sizeof*m->t0);for(int k=m->fr?0:m->n-1;k<m->n;k++){m->c[k]=calloc(1LL<<m->lg[k],8);m->t0[k]=calloc(1LL<<m->lg[k],8);}}
static void done(M*m){for(int k=0;k<m->n;k++){free(m->c[k]);free(m->t0[k]);}free(m->c);free(m->t0);}
/* tab: for state q and symbol s, entries (write, move, next); negative next = halt code. A word packs v/2 tape cells of two bits. ideal!=0 runs on a perfect tape. */
int64_t run(int K,int v,int w,int fr,int nl,const int32_t*lg,double*r,double*G,double*pe,int ns,int32_t*tab,int32_t*tape,int nt,int64_t off,int64_t max,uint64_t sd,int ideal,double*T,int64_t*bad,int64_t*hits,int32_t*out,int32_t*halt){
  M m={K,v,w,fr,nl,lg,r,G,pe,0,0,0,0,hits};seed(sd);init(&m);int64_t pk=v/2,n=(1LL<<K)*pk,p=off,st=0;uint8_t*id=calloc(n,1);int q=0;
#define RC(a) ((int)(get(&m,(a)/pk)>>(2*((a)%pk))&3))
#define WC(a,s) do{int64_t A=(a)/pk,h=2*((a)%pk),x=get(&m,A);put(&m,A,(x&~(3LL<<h))|(int64_t)(s)<<h);}while(0)
  for(int i=0;i<nt;i++){int64_t a=(off+i)%n;if(ideal)id[a]=tape[i];else if(tape[i])WC(a,tape[i]);}
  double t0=m.t;for(int k=0;k<nl;k++)hits[k]=0;*halt=-99;
  while(st<max){int64_t a=((p%n)+n)%n;int64_t A=a/pk,h=2*(a%pk),x=ideal?0:get(&m,A);int c=ideal?id[a]:(int)(x>>h&3);if(c>=ns)break;int32_t*e=tab+3*(q*ns+c);if(e[2]==999)break;
    if(e[0]!=c){if(ideal)id[a]=e[0];else put(&m,A,(x&~(3LL<<h))|(int64_t)e[0]<<h);}p+=e[1];q=e[2];st++;if(q<0){*halt=q;break;}}
  *T=m.t-t0;*bad=m.bad;
  if(out)for(int64_t a=0;a<n;a++)out[a]=ideal?id[a]:RC(a);
  done(&m);free(id);return st;}
/* memory test: values written to u words spread over the memory, then n random reads and writes among them; returns the number of wrong reads */
int64_t work(int K,int v,int w,int fr,int nl,const int32_t*lg,double*r,double*G,double*pe,int64_t u,int64_t nop,double pw,uint64_t sd,double*T,int64_t*hits){
  M m={K,v,w,fr,nl,lg,r,G,pe,0,0,0,0,hits};seed(sd);init(&m);int64_t*tr=calloc(u,8),wrong=0,mv=(1LL<<v)-1;
  for(int64_t i=0;i<u;i++){tr[i]=nx()&mv;put(&m,i,tr[i]);}
  double t0=m.t;for(int k=0;k<nl;k++)hits[k]=0;
  for(int64_t i=0;i<nop;i++){int64_t a=nx()%u;if(un()<pw){tr[a]=nx()&mv;put(&m,a,tr[a]);}else wrong+=get(&m,a)!=tr[a];}
  *T=m.t-t0;done(&m);free(tr);return wrong;}
