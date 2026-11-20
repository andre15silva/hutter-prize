// Simulate the leader's carry-less 32-bit binary arithmetic coder (floor_stage::Mid + byte renorm)
// on synthetic bit streams with known probabilities; compare bytes out to ideal sum(-log2 p).
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
static uint64_t s=88172645463325252ULL; static double rnd(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int argc,char**argv){
  long N=atol(argv[1]); double frac_easy=atof(argv[2]); double eps=atof(argv[3]); int bits16=atoi(argv[4]);
  uint32_t x1=0,x2=0xffffffff; long out=0; double ideal=0, ideal_q=0; long small=0;
  for(long i=0;i<N;i++){
    double p1; // prob of 1
    double u=rnd();
    if(u<frac_easy){ double e=eps*exp(4*rnd()-2); p1 = (rnd()<0.5)? e : 1-e; }
    else { p1 = 0.05+0.9*rnd(); }
    int bit = rnd()<p1;
    uint32_t p32;
    if(bits16){ unsigned p16=1+(unsigned)(65534*p1); p32=(uint32_t)p16<<16; }
    else { double q=p1*4294967296.0; if(q<1)q=1; if(q>4294967295.0)q=4294967295.0; p32=(uint32_t)q; }
    double pq=p32/4294967296.0;
    ideal += -log2(bit?p1:1-p1); ideal_q += -log2(bit?pq:1-pq);
    if(x2-x1<(1u<<16)) small++;
    uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2-x1)*(uint64_t)p32)>>32);
    if(bit) x2=xmid; else x1=xmid+1;
    while(((x1^x2)&0xff000000)==0){ out++; x1<<=8; x2=(x2<<8)+255; }
  }
  out+=1;
  printf("N=%ld easy=%.3f eps=%.1e 16bit=%d  ideal=%.0f B  quantised-ideal=%.0f B  coder=%ld B  coder-over-quant=%.6f%%  quant-over-ideal=%.6f%% bits/bit=%.4f small-range-frac=%.2e\n",
    N,frac_easy,eps,bits16,ideal/8,ideal_q/8,out,100*(out-ideal_q/8)/(ideal_q/8),100*(ideal_q-ideal)/ideal,ideal/N,(double)small/N);
}
