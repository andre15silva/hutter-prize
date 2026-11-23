# Exact coded cost (from slot 09's L1 dump, run 18364229) of the page-id-delta field of part A of the
# metadata block, i.e. the bytes that carry the article order in the archive.
import numpy as np, sys, collections, math
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
a=np.memmap(sys.argv[1],dtype=dt,mode='r',shape=(8_000_000,))
b=np.asarray(a['b']); fin=np.asarray(a['fin'],dtype=np.float64)
nl=np.flatnonzero(b==10)
NN=243425
starts=np.concatenate([[nl[2]+1], nl[3:3+NN-1]+1]); ends=nl[2+1:2+1+NN]   # line i = [starts[i], ends[i])
assert len(starts)==NN and len(ends)==NN
dcost=np.zeros(NN); rcost=np.zeros(NN); delta=np.zeros(NN,dtype=np.int64); lcost=np.zeros(NN)
for i in range(NN):
    s,e=starts[i],ends[i]
    j=s
    while j<e and (b[j]==0x2d or 0x30<=b[j]<=0x39): j+=1
    txt=bytes(b[s:j]).decode()
    delta[i]=int(txt) if txt not in ('','-') else 0
    dcost[i]=fin[s:j].sum()
    lcost[i]=fin[s:e+1].sum()
    rcost[i]=lcost[i]-dcost[i]
pid=np.cumsum(delta)
print('part A lines',NN,'stream bytes',ends[-1]-starts[0]+1)
print('part A total cost B %.0f ; delta field B %.0f ; rest B %.0f'%(lcost.sum()/8,dcost.sum()/8,rcost.sum()/8))
print('page ids: min %d max %d unique %d'%(pid.min(),pid.max(),len(np.unique(pid))))
# entropy references
n=NN
log2fact=sum(math.log2(k) for k in range(1,n+1))
print('log2(n!) bytes %.0f'%(log2fact/8))
# by delta class
cls=collections.OrderedDict()
for name,m in [('d=1',delta==1),('2..9',(delta>=2)&(delta<=9)),('10..999',(delta>=10)&(delta<=999)),('>=1000',delta>=1000),('<0',delta<0),('0',delta==0)]:
    cls[name]=(int(m.sum()),dcost[m].sum()/8)
for k,v in cls.items(): print('%-8s lines %7d  delta cost B %9.0f  bits/line %.2f'%(k,v[0],v[1],8*v[1]/max(v[0],1)))
# by stream rank segments of 10k lines
np.save(sys.argv[2]+'/partA_delta.npy',delta); np.save(sys.argv[2]+'/partA_dcost.npy',dcost); np.save(sys.argv[2]+'/partA_rcost.npy',rcost)
for k in range(0,NN,20000):
    m=slice(k,min(k+20000,NN))
    print('rank %6d..: delta cost B %8.0f  rest B %8.0f  frac |d|<10 %.2f'%(k,dcost[m].sum()/8,rcost[m].sum()/8,np.mean(np.abs(delta[m])<10)))
