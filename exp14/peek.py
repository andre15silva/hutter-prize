import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
G=13_100_000
cls=np.load('cls_g13.npy')
for off in [int(x) for x in sys.argv[2:]]:
    bb=bytes(np.asarray(d['b'][G+off:G+off+400])); cc=cls[off:off+400]
    print('---',off)
    print(bb)
    print(''.join(str(x) for x in cc))
