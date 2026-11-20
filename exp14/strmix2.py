"""Slot 14 attempt 2: context string models (co-citation via in-link neighbours, recent pages, global) for link
targets and titles, mixed at string level with the coder's exact costs (slot 09 dump)."""
import numpy as np, sys, math
from collections import defaultdict, deque, Counter
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
GATE=13_023_914
b=np.asarray(d['b'][GATE:]); fin=np.asarray(d['fin'][GATE:],dtype=np.float64)
bb=b.tobytes(); n=len(bb)
cum=np.concatenate([[0.0],np.cumsum(fin)]); tot=cum[-1]
A=bytes.fromhex("20204c2fdf984e0a")
ev=[]; i=0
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
def norm(key):  # case-fold first letter mark so [x] and [@x] share
    return key[1:] if key[:1]==b'@' else key
glob=Counter(); G=[0]
linkers=defaultdict(list)          # norm target -> page indices that linked it
page_t=[]                          # page index -> Counter of norm targets
recent=deque(maxlen=8)
titles=set()
cur=None; nbr=Counter(); nbrN=0; rec_c=Counter(); recN=0
grid=np.array([0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9])
cl={0:np.zeros(len(grid)),1:np.zeros(len(grid))}
out=[]
LAM=(0.45,0.35,0.20)
for (s,e,kind) in ev:
    key=bb[s:e]; nk=norm(key)
    bcost=cum[e+1]-cum[s]; tcost=fin[e]
    if kind==0:
        # title: candidates = targets of recent pages not yet titles (+ global in-link)
        pr = (rec_c[nk]/recN if recN else 0.0); pg=(glob[nk]/G[0] if G[0] else 0.0)
        p = 0.7*pr+0.3*pg if nk not in titles else 0.0
        pa = p*0.5  # case/form: half mass, conservative
        a = -math.log2(pa)+tcost if pa>0 else float('inf')
    else:
        pn=(nbr[nk]/nbrN if nbrN else 0.0); pr=(rec_c[nk]/recN if recN else 0.0); pg=(glob[nk]/G[0] if G[0] else 0.0)
        p=LAM[0]*pn+LAM[1]*pr+LAM[2]*pg
        pa=p*(0.9 if key[:1]==b'@' else 0.1)
        a=-math.log2(pa)+tcost if pa>0 else float('inf')
    wi=int(np.argmin(cl[kind])); w=grid[wi]
    PA=0.0 if a==float('inf') else 2.0**(-a); PB=2.0**(-bcost)
    mix=-math.log2(w*PA+(1-w)*PB); cl[kind]+=-np.log2(grid*PA+(1-grid)*PB)
    out.append((s,e,kind,bcost,min(a,1e9),mix))
    if kind==0:
        if cur is not None:
            page_t.append(cur); recent.append(cur)
            rec_c=Counter(); [rec_c.update(x) for x in recent]; recN=sum(rec_c.values())
        else: pass
        cur=Counter(); titles.add(nk)
        # neighbours: pages that linked to this title
        nbr=Counter()
        for pi in linkers.get(nk,[])[-50:]:
            nbr.update(page_t[pi] if pi<len(page_t) else {})
        nbrN=sum(nbr.values())
    else:
        if cur is None: continue
        cur[nk]+=1; glob[nk]+=1; G[0]+=1
        linkers[nk].append(len(page_t))
r=np.array(out); np.save(sys.argv[2],r)
for kind,nm in [(0,'titles'),(1,'targets')]:
    m=r[:,2]==kind; B=r[m,3].sum(); M=r[m,5].sum(); fin_a=r[m,4]<1e8
    print(f'{nm}: n={m.sum()} coder KB={B/8e3:.1f} mix KB={M/8e3:.1f} saving KB={(B-M)/8e3:.2f} model-covered={fin_a.mean():.3f} model bits(covered)={r[m][fin_a,4].mean():.2f} coder bits(covered)={r[m][fin_a,3].mean():.2f} frac model<coder={(r[m][:,4]<r[m][:,3]).mean():.3f} w={grid[int(np.argmin(cl[kind]))]}')
