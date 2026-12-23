/* The addressed memory unit cell by cell: one port, one access per step. Even steps serve the program, odd step 2j+1 serves the refresh engine of level j mod n.
   A program read decodes and restores a word bit by bit (2 w r own steps), a program write takes w r own steps. A refresh engine reads the r copies of one bit
   and writes them back, bit after bit and word after word, so its period is 4 n w m r steps. If the program writes the word that an engine is working on, the
   engine lets the rest of this word pass without writing (cancel flag), because the word is being renewed anyway. */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static uint64_t z;
static double un(void){z^=z>>12;z^=z<<25;z^=z>>27;return ((z*2685821657736338717ULL)>>11)*0x1.0p-53;}
typedef struct{int64_t m,r;int8_t*x;int64_t*t;int64_t i,b,c,ones;int ph,bit,cancel;}Lv;
static Lv L[8];static int n,w,K,v;static int64_t t,*nref,*npro,*agemax,*slots;static double beta;
static int acc(Lv*l,int k,int64_t p,int wr,int val){                    /* one access of the port */
  if(wr){l->x[p]=val;l->t[p]=t;return 0;}
  int64_t h=t-l->t[p];if(h>agemax[k])agemax[k]=h;double u=un();return u<.5*(1+pow(1.+h,-beta))?l->x[p]:1-l->x[p];}
static void refresh(int k){Lv*l=&L[k];int64_t p=(l->i*w+l->b)*l->r+l->c;nref[k]++;
  if(!l->ph)l->ones+=acc(l,k,p,0,0);else if(!l->cancel)acc(l,k,p,1,l->bit);
  if(++l->c==l->r){l->c=0;if(!l->ph){l->bit=2*l->ones>l->r;l->ones=0;l->ph=1;}else{l->ph=0;if(++l->b==w){l->b=0;l->cancel=0;if(++l->i==l->m)l->i=0;}}}}
static void own(void){if(t&1){refresh((int)((t>>1)%n));t++;}(*npro)++;} /* let the refresh slot pass, then the next step belongs to the program */
static void end(void){t++;}
static int64_t rd(int k,int64_t i){Lv*l=&L[k];int64_t a=0;for(int b=0;b<w;b++){int64_t o=0;for(int64_t c=0;c<l->r;c++){own();o+=acc(l,k,(i*w+b)*l->r+c,0,0);end();}
    int q=2*o>l->r;for(int64_t c=0;c<l->r;c++){own();acc(l,k,(i*w+b)*l->r+c,1,q);end();}a|=(int64_t)q<<b;}return a;}
static void wr(int k,int64_t i,int64_t a){Lv*l=&L[k];for(int b=0;b<w;b++)for(int64_t c=0;c<l->r;c++){own();if(l->i==i)l->cancel=1;acc(l,k,(i*w+b)*l->r+c,1,a>>b&1);end();}}
#define VAL(x) ((x)>>(v+K)&1)
#define DIR(x) ((x)>>(v+K+1)&1)
#define ADR(x) ((x)>>v&((1LL<<K)-1))
static int64_t get(int64_t a,int*lev,int*dirty){int k;int64_t x;*dirty=0;for(k=0;;k++){x=rd(k,a%L[k].m);if((VAL(x)&&ADR(x)==a)||k==n-1)break;}
  int64_t u=x&((1LL<<v)-1);*lev=k;for(int j=0;j<k;j++){int64_t i=a%L[j].m,y=rd(j,i),b=ADR(y);if(VAL(y)&&DIR(y)&&b!=a){*dirty+=1;wr(j+1,b%L[j+1].m,y);}wr(j,i,u|a<<v|1LL<<(v+K));}return u;}
/* ops random operations; log: address, write?, level that served it, words written back, port steps */
int64_t port(int n_,int v_,int K_,const int64_t*m,const int64_t*r,double beta_,int64_t ops,double pw,uint64_t sd,int64_t*ages,int64_t*refs,int64_t*prog,int64_t*log,double*T){
  n=n_;v=v_;K=K_;w=v+K+2;beta=beta_;z=sd*2+1;for(int i=0;i<20;i++)un();t=0;nref=refs;npro=prog;agemax=ages;int64_t bad=0,*tr=calloc(1LL<<K,8);
  for(int k=0;k<n;k++){Lv*l=&L[k];*l=(Lv){m[k],r[k],calloc(m[k]*w*r[k],1),calloc(m[k]*w*r[k],8),0,0,0,0,0,0,0};}
  for(int64_t o=0;o<ops;o++){int64_t a=(int64_t)(un()*(1LL<<K)),t0=t,u;int lev,d,q=un()<pw;u=get(a,&lev,&d);bad+=u!=tr[a];
    if(q){tr[a]=(int64_t)(un()*(1LL<<v));wr(0,a%L[0].m,tr[a]|a<<v|1LL<<(v+K)|1LL<<(v+K+1));}log[5*o]=a;log[5*o+1]=q;log[5*o+2]=lev;log[5*o+3]=d;log[5*o+4]=t-t0;}
  *T=t;for(int k=0;k<n;k++){free(L[k].x);free(L[k].t);}free(tr);return bad;}
