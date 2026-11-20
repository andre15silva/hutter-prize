import numpy as np, sys
dt=np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
d=np.memmap(sys.argv[1],dtype=dt,mode='r')
b=np.asarray(d['b']); fin=np.asarray(d['fin'],dtype=np.float64)
G=13_100_000
b=b[G:]; fin=fin[G:]
n=len(b); tot=fin.sum()
print('region bytes',n,'coded KB',tot/8e3, 'bpc',tot/n)
def spans(open_, close):
    o=np.frombuffer(open_,dtype=np.uint8); c=np.frombuffer(close,dtype=np.uint8)
    # depth via cumulative sums of open/close markers
    mo=(b[:-1]==o[0])&(b[1:]==o[1]); mc=(b[:-1]==c[0])&(b[1:]==c[1])
    ev=np.zeros(n,dtype=np.int32); ev[1:][mo]+=1; ev[:-1][mc]-=1  # inside starts after first open char.. approx
    dep=np.cumsum(ev)
    return dep>0
lk=spans(b'[[',b']]'); tp=spans(b'{{',b'}}')
# pipe inside link marks start of shown text
for name,m in [('links [[..]]',lk),('templates {{..}}',tp)]:
    print(f'{name}: bytes {m.mean()*100:.2f}%  bits {fin[m].sum()/tot*100:.2f}%  KB {fin[m].sum()/8e3:.0f}  bpc {fin[m].mean():.3f}')
# link target part: inside link before first '|'
bar=(b==ord('|'))
# per position: inside link and no '|' since link open
lo=np.flatnonzero((b[:-1]==91)&(b[1:]==91))
seg=np.zeros(n,dtype=np.int64); seg[lo]=1; segid=np.cumsum(seg)
barcum=np.cumsum(bar)
# bar count at each link open
bo=np.zeros(len(lo)+1,dtype=np.int64); bo[1:]=barcum[lo]
tgt=lk & (barcum==bo[segid]) & (segid>0)
print(f'link target part: bytes {tgt.mean()*100:.2f}% bits {fin[tgt].sum()/tot*100:.2f}% KB {fin[tgt].sum()/8e3:.0f} bpc {fin[tgt].mean():.3f}')
print('links count',len(lo))
# cost of first byte after '[['
fb=lo+2; fb=fb[fb<n]
print('first target byte mean bits',fin[fb].mean(), 'second',fin[fb+1].mean())
