import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
a=np.memmap(sys.argv[1],dtype=dt,mode='r')
lo=int(18.93e6)
b=np.asarray(a['b'][lo:]); f=np.asarray(a['fin'][lo:],dtype=np.float64); tf=np.asarray(a['tf'][lo:],dtype=np.float64)
tot=f.sum()
prev=np.concatenate([[10],b[:-1]])
cls={}
hi=b>=0x80; prevhi=prev>=0x80
cls['code byte, first (prev<0x80)']=hi&~prevhi
cls['code byte, continuation']=hi&prevhi
cls['digit']=(b>=0x30)&(b<=0x39)
cls['space']=b==0x20
cls['newline']=b==10
cls['@ (cap mark)']=b==0x40
cls['[ ]']=(b==0x5b)|(b==0x5d)
cls['lowercase ascii']=(b>=0x61)&(b<=0x7a)
cls['uppercase ascii']=(b>=0x41)&(b<=0x5a)&(b!=0x40)
cls['punct .,;:()\'"-']=np.isin(b,np.frombuffer(b".,;:()'\"-",dtype=np.uint8))
used=np.zeros(len(b),bool)
print('zone bytes',len(b),'cost B %.0f'%(tot/8))
for k,m in cls.items():
    m=m&~used; used|=m
    print('%-32s bytes %5.1f%%  cost %5.1f%%  bits/byte %.3f  tf-alone bits/byte %.3f'%(k,100*m.mean(),100*f[m].sum()/tot,f[m].mean(),tf[m].mean()))
m=~used; print('%-32s bytes %5.1f%%  cost %5.1f%%  bits/byte %.3f'%('other',100*m.mean(),100*f[m].sum()/tot,f[m].mean()))
