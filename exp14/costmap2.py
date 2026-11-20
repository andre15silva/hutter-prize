import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
G=13_100_000
b=np.asarray(d['b'][G:]); fin=np.asarray(d['fin'][G:],dtype=np.float64)
n=len(b); tot=fin.sum()
print('region bytes',n,'coded KB',round(tot/8e3),'bpc',tot/n)
def depth(o,c):
    ev=np.zeros(n,dtype=np.int32); ev[b==o]=1; ev[b==c]=-1
    dep=np.cumsum(ev); 
    # reset negatives crudely per line
    return dep
P,R,Q,M=ord('P'),ord('R'),ord('Q'),ord('M')
# templates: python loop-free state machine is hard; do a simple loop in chunks with numba-free approach
bb=b.tobytes()
cls=np.zeros(n,dtype=np.uint8)  # 0 text,1 link target,2 link shown,3 tmpl name,4 tmpl param name,5 tmpl value, 6 table
import re
# simple scanner in python over bytes (36M) -- ok-ish speed
ld=0; td=0; state=0; ltgt=False
out=bytearray(n)
for i,c in enumerate(bb):
    if c==91: ld+=1; ltgt=True; out[i]=1; continue
    if c==93:
        if ld>0: ld-=1
        out[i]=1 if ltgt else 2; ltgt=False if ld==0 else ltgt; continue
    if c==P: td+=1; state=3; out[i]=3; continue
    if c==R:
        if td>0: td-=1
        out[i]=5; state=5 if td>0 else 0; continue
    if c==10 and td==0: ld=0
    if ld>0:
        if c==Q: ltgt=False
        out[i]=1 if ltgt else 2; continue
    if td>0:
        if c==Q: state=4; out[i]=4; continue
        if c==M and state==4: state=5; out[i]=5; continue
        out[i]=state; continue
    out[i]=0
cls=np.frombuffer(bytes(out),dtype=np.uint8)
names=['text','link target','link shown','tmpl name','tmpl param name','tmpl value']
for k,nm in enumerate(names):
    m=cls==k
    print(f'{nm:16s} bytes {m.mean()*100:6.2f}%  bits {fin[m].sum()/tot*100:6.2f}%  KB {fin[m].sum()/8e3:8.0f}  bpc {fin[m].mean():.3f}')
np.save('cls_g13.npy',cls)
