"""Slot 14 attempt 3 (family: template structure) + cold-start profile of long pages.
(A) final cost by position for pages >= 8192 B; (B) template parameter names as strings: count model on
(template name, previous param) -> name, mixed at string level with the coder's exact costs."""
import numpy as np, sys, math
from collections import defaultdict, Counter
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
GATE=13_023_914
b=np.asarray(d['b'][GATE:]); fin=np.asarray(d['fin'][GATE:],dtype=np.float64)
bb=b.tobytes(); n=len(bb); cum=np.concatenate([[0.0],np.cumsum(fin)]); tot=cum[-1]
A=bytes.fromhex("20204c2fdf984e0a")
anch=[]; i=0
while True:
    j=bb.find(A,i)
    if j<0: break
    anch.append(j+8); i=j+8
anch.append(n)
# (A)
edges=[0,64,256,512,1024,2048,4096,8192]
acc=np.zeros(len(edges)); cntb=np.zeros(len(edges))
for s,e in zip(anch[:-1],anch[1:]):
    if e-s<16384: continue
    for q,(lo,hi) in enumerate(zip(edges,edges[1:]+[e-s])):
        acc[q]+=cum[s+hi]-cum[s+lo]; cntb[q]+=hi-lo
print('(A) long pages (>=16 KB): bits/byte by position', [(lo, round(acc[q]/cntb[q],3)) for q,lo in enumerate(edges)])
rest=acc[-1]/cntb[-1]; excess=sum(acc[q]-rest*cntb[q] for q in range(len(edges)-1))
print('    excess bits of the first 8 KB over the rest: KB',excess/8e3,'pages',int(cntb[-1]>0))
# (B)
P,R,Q,M,NL,LB,RB=ord('P'),ord('R'),ord('Q'),ord('M'),10,ord('['),ord(']')
ctx2=defaultdict(Counter); ctx1=defaultdict(Counter); glob=Counter()
grid=np.array([0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9]); cl=np.zeros(len(grid))
out=[]; nm_bits=0.0; tn_bits=0.0
pi=0
for s,e in zip(anch[:-1],anch[1:]):
    stack=[]; ld=0; i=s
    while i<e:
        c=bb[i]
        if c==LB: ld+=1
        elif c==RB: ld=max(0,ld-1)
        elif c==P and ld==0:
            j=i+1
            while j<e and bb[j] not in (Q,R,NL,P): j+=1
            tn_bits+=cum[j+1]-cum[i+1]
            stack.append([bb[i+1:j].strip(),b'^']); i=j; continue
        elif c==R and ld==0 and stack: stack.pop()
        elif c==Q and ld==0 and stack:
            j=i+1
            while j<e and j-i<60 and bb[j] not in (M,Q,R,NL,P,LB): j+=1
            if j<e and bb[j]==M and j>i+1:
                key=bb[i+1:j]; tname,prev=stack[-1]
                bcost=cum[j+1]-cum[i+1]; tcost=fin[j]
                c2=ctx2[(tname,prev)]; c1=ctx1[tname]
                n2=sum(c2.values()); n1=sum(c1.values()); ng=sum(glob.values())
                p=0.0
                if n2: p+=0.6*c2[key]/n2
                if n1: p+=0.3*c1[key]/n1
                if ng: p+=0.1*glob[key]/ng
                a=-math.log2(p)+tcost if p>0 else float('inf')
                w=grid[int(np.argmin(cl))]
                PA=0.0 if a==float('inf') else 2.0**(-a); PB=2.0**(-bcost)
                mix=-math.log2(w*PA+(1-w)*PB); cl+=-np.log2(grid*PA+(1-grid)*PB)
                out.append((bcost,min(a,1e9),mix,n2))
                c2[key]+=1; c1[key]+=1; glob[key]+=1; stack[-1][1]=key
                nm_bits+=bcost
                i=j+1; continue
        i+=1
r=np.array(out)
print(f'(B) template names KB {tn_bits/8e3:.1f}; param names n={len(r)} coder KB={r[:,0].sum()/8e3:.1f} ({r[:,0].sum()/tot*100:.2f}% of region) mix KB={r[:,2].sum()/8e3:.1f} saving KB={(r[:,0]-r[:,2]).sum()/8e3:.2f} oracle KB={np.maximum(0,r[:,0]-r[:,1]).sum()/8e3:.2f} coder bits/name={r[:,0].mean():.2f} model bits/name={np.minimum(r[:,1],60).mean():.2f} w={grid[int(np.argmin(cl))]}')
