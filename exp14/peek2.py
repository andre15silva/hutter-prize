import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
A=bytes.fromhex("20204c2fdf984e0a")
lo=int(sys.argv[2]); seg=np.asarray(d[lo:lo+3_000_000])
bb=bytes(seg['b']); 
i=0; k=0
while k<int(sys.argv[3]):
    j=bb.find(A,i); 
    if j<0: break
    s=j+8; e=bb.find(b'\n',s)
    e2=min(e+60,len(bb))
    print(repr(bb[s-30:e2]))
    print(' title-line bits %.1f  len %d ; costs:'%(seg['fin'][s:e+1].sum(),e+1-s), ' '.join('%.1f'%x for x in seg['fin'][s:e+1]))
    i=s; k+=1
