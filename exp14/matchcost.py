import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
G=13_023_914
b=np.asarray(d['b'][G:]); fin=np.asarray(d['fin'][G:],dtype=np.float64); ml=np.asarray(d['ml'][G:]).astype(int); mb=np.asarray(d['mb'][G:])
tot=fin.sum()
hit=mb==b
for lo,hi in [(0,1),(1,8),(8,16),(16,32),(32,64),(64,128),(128,255),(255,256)]:
    m=(ml>=lo)&(ml<hi)
    if m.sum()==0: continue
    print(f'ml {lo:3d}-{hi:3d}: bytes {m.mean()*100:6.2f}% bits {fin[m].sum()/tot*100:6.2f}% bpc {fin[m].mean():.3f} hit {hit[m].mean():.3f} bpc(hit) {fin[m&hit].mean():.3f} bpc(miss) {fin[m&~hit].mean() if (m&~hit).any() else 0:.2f} KB(miss) {fin[m&~hit].sum()/8e3:.0f}')
