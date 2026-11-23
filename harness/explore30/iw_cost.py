import numpy as np, re, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
a=np.memmap(sys.argv[1],dtype=dt,mode='r')
lo=int(18.93e6); hi=len(a)
b=bytes(np.asarray(a['b'][lo:hi])); fin=np.asarray(a['fin'][lo:hi],dtype=np.float64)
cs=np.concatenate([[0],np.cumsum(fin)])
pat=re.compile(rb'(?m)^\[((?:[a-z][a-z\-]{1,11})|(?:[\x80-\xff]{1,3}))J([^\n\]]*)\]$')
n=0; tot=0; head=0; titl=0; empty=0; emptycost=0; nbytes=0
for m in pat.finditer(b):
    s,e=m.start(),m.end()+1   # include newline
    c=cs[e]-cs[s]; tot+=c; n+=1; nbytes+=e-s
    hc=cs[m.start(2)]-cs[s]; head+=hc; titl+=c-hc
    if m.group(2)==b'': empty+=1; emptycost+=c
print('zone bytes',hi-lo,'zone cost B %.0f'%(cs[-1]/8))
print('interwiki lines',n,'stream bytes',nbytes,'cost B %.0f'%(tot/8),'share of zone %.4f'%(tot/cs[-1]))
print('  [lang J part B %.0f (%.2f bits/line); title+close B %.0f'%(head/8,head/n,(tot-head)/8))
print('  empty-title (repeat) lines',empty,'cost B %.0f  (%.2f bits/line)'%(emptycost/8,emptycost/max(empty,1)))
print('  nonempty lines',n-empty,'cost B %.0f (%.1f bits/line)'%((tot-emptycost)/8,(tot-emptycost)/max(n-empty,1)))
