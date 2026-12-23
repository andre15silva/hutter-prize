import os,sys
WIN=501070; ART=38*WIN; LATE=200*WIN
R=os.environ['HP_RUNS']
def load(d):
    cp={}
    for l in open(os.path.join(d,'l1_progress.tsv')):
        if l[0]=='#': continue
        f=l.rstrip('\n').split('\t')
        cp[int(f[0])]=(int(f[1]),float(f[2]),float(f[3]),float(f[6]),float(f[7]),int(f[8]),int(f[9]))
    return cp
rows=[l.split('\t') for l in open(R+'/02-report/stream_rate.tsv') if l[0].isdigit()]
out=[int(r[2]) for r in rows]; end=int(rows[-1][1])
def fac(P):
    a,p=ART//WIN,P//WIN
    return sum(out[a:])/sum(out[a:p]), (end-ART)/(P-ART)
D={k:load(f'{R}/42-eg2port/l1/{k}') for k in ['ctl','b5','b5w','b5h','b5wh','b5wl']}
for P in [22548150, 25053500, 149819930]:
    fb,fs=fac(P)
    print(f'P={P:,} F_bytes {fb:.3f} F_stream {fs:.3f}')
    for n,x,y in [('#1a|b5','b5','b5w'),('#1a|b5h','b5h','b5wh'),('#2h|b5','b5','b5h'),('#2|b5w','b5w','b5wl')]:
        X,Y=D[x],D[y]
        if P not in X or P not in Y: print(' missing',n); continue
        dpre=Y[ART][0]-X[ART][0]; dart=(Y[P][0]-Y[ART][0])-(X[P][0]-X[ART][0])
        ia=(Y[P][5]-Y[ART][5])/(X[P][5]-X[ART][5])-1
        print(f'  {n:8s} dpre {dpre:+6d} dart {dart:+7d} (a) {(dpre+dart*fb)/1e3:+7.1f} (b) {(dpre+dart*fs)/1e3:+7.1f} KB  dinstr_art {100*ia:+.3f}%')
