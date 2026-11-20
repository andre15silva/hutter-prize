import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
b=np.asarray(d['b']); fin=np.asarray(d['fin'],dtype=np.float64); tf=np.asarray(d['tf'],dtype=np.float64)
A=bytes.fromhex("20204c2fdf984e0a")
m=b[:len(b)-7]==A[0]
for k in range(1,8): m&=b[k:len(b)-7+k]==A[k]
anch=np.flatnonzero(m)+8
anch=anch[anch>13_100_000]
print('pages',len(anch))
starts=anch[:-1]; ends=anch[1:]; L=ends-starts
print('page len pct',np.percentile(L,[10,50,90,99]))
# position bins
edges=[0,16,32,64,128,256,512,1024,2048,4096,8192,1<<30]
pos=np.zeros(len(b),dtype=np.int64)-1
for s,e in zip(starts,ends): pos[s:e]=np.arange(e-s)
sel=pos>=0
tot=fin[sel].sum()
print('total bits in pages',tot/8/1e6,'MB')
for lo,hi in zip(edges[:-1],edges[1:]):
    mm=sel&(pos>=lo)&(pos<hi)
    n=mm.sum()
    if n: print(f'{lo:6d}-{hi:<10d} n={n:10d} fin={fin[mm].mean():.3f} tf={tf[mm].mean():.3f}')
# excess over steady state (bytes >=1024) by page, for pages > 2048 long
steady=fin[sel&(pos>=1024)].mean()
mm=sel&(pos<512)
print('steady',steady,'excess bits in first 512 B:',(fin[mm]-steady).sum()/8/1e3,'KB over',len(starts),'pages')
