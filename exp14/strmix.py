"""Slot 14: whole-string model of link targets and page titles mixed with the coder's exact costs.
python -I strmix.py l1_dump.bin out.npz
Region: stream bytes >= GATE (behind the metadata blocks). Exact per-byte final costs from slot 09's dump."""
import numpy as np, sys, math
from collections import defaultdict
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
GATE=13_023_914
b=np.asarray(d['b'][GATE:]); fin=np.asarray(d['fin'][GATE:],dtype=np.float64)
bb=b.tobytes(); n=len(bb)
cum=np.concatenate([[0.0],np.cumsum(fin)])
tot=cum[-1]
A=bytes.fromhex("20204c2fdf984e0a")
# events: titles (after anchor) and link targets ('[' not adjacent to '[')
ev=[]
i=0
while True:
    j=bb.find(A,i)
    if j<0: break
    s=j+8; e=bb.find(b'\n',s)
    if e<0: break
    ev.append((s,e,0)); i=s
LB=ord('['); TERM=set(b'Q]#\n')
k=bb.find(b'[',0)
while k>=0:
    if not ((k>0 and bb[k-1]==LB) or (k+1<n and bb[k+1]==LB)):
        e=k+1
        while e<n and bb[e] not in TERM and e-k<200: e+=1
        if e<n and bb[e] in TERM and e>k+1: ev.append((k+1,e,1))
    k=bb.find(b'[',k+1)
ev.sort()
print('titles',sum(1 for x in ev if x[2]==0),'targets',sum(1 for x in ev if x[2]==1))
cnt=defaultdict(float); C=[0.0]
title_seen=set()
inlink=defaultdict(float); Cin=[0.0]   # targets linked but not yet a title
grid=np.array([0.02,0.05,0.1,0.2,0.3,0.5,0.7])
cumloss={0:np.zeros(len(grid)),1:np.zeros(len(grid))}
rec=[]
for (s,e,kind) in ev:
    key=bb[s:e]
    bcost=cum[e+1]-cum[s]          # coder: target bytes + terminator
    tcost=fin[e]
    if kind==1:
        c=cnt.get(key,0.0); den=C[0]+1.0
        a = (-math.log2(c/den) + tcost) if c>0 else float('inf')
    else:
        c=inlink.get(key,0.0); den=Cin[0]+1.0
        a = (-math.log2(c/den) + tcost) if c>0 else float('inf')
    # mixture with grid weights; choose w by cumulative loss so far (causal)
    wi=int(np.argmin(cumloss[kind])); w=grid[wi]
    pa=0.0 if a==float('inf') else 2.0**(-a); pb=2.0**(-bcost)
    mix=-math.log2(w*pa+(1-w)*pb)
    cumloss[kind]+= -np.log2(grid*pa+(1-grid)*pb)
    rec.append((s,e,kind,bcost,a,mix,c))
    # updates
    if kind==1:
        cnt[key]=cnt.get(key,0.0)+1.0; C[0]+=1.0
        if key not in title_seen: inlink[key]=inlink.get(key,0.0)+1.0; Cin[0]+=1.0
    else:
        title_seen.add(key)
        if key in inlink: Cin[0]-=inlink.pop(key)
        cnt[key]=cnt.get(key,0.0)+1.0; C[0]+=1.0
r=np.array([(x[0],x[1],x[2],x[3],min(x[4],1e9),x[5],x[6]) for x in rec])
np.save(sys.argv[2],r)
print('region coded KB',tot/8e3)
for kind,nm in [(0,'titles'),(1,'targets')]:
    m=r[:,2]==kind
    B=r[m,3].sum(); M=r[m,5].sum(); seen=(r[m,6]>0)
    print(f'{nm}: n={m.sum()} coder KB={B/8e3:.1f} ({B/tot*100:.2f}% of region) mix KB={M/8e3:.1f} saving KB={(B-M)/8e3:.2f}  seen-before frac={seen.mean():.3f}  coder bits/str seen={r[m][seen,3].mean():.2f} unseen={r[m][~seen,3].mean():.2f} model bits seen={r[m][seen,4].mean():.2f}  best w={grid[int(np.argmin(cumloss[kind]))]}')
