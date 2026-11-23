import re, sys, collections
data = open(sys.argv[1],'rb').read()
N=len(data)
iw = re.compile(rb'\[\[([a-z]{2,3}(?:-[a-z]{2,8})*|simple|zh-min-nan|be-x-old):([^\]\n]*)\]\]')
tot=0; cnt=0; same=0; samebytes=0; langs=collections.Counter()
# page titles
pages = [(m.start(), m.group(1)) for m in re.finditer(rb'<title>([^<]*)</title>', data)]
import bisect
starts=[p for p,_ in pages]
for m in iw.finditer(data):
    lang=m.group(1)
    if lang in (b'Image',b'image',b'Category',b'category'): continue
    cnt+=1; tot+=len(m.group(0)); langs[lang]+=1
    i=bisect.bisect_right(starts,m.start())-1
    if i>=0 and m.group(2)==pages[i][1]:
        same+=1; samebytes+=len(m.group(2))
print('N',N,'pages',len(pages))
print('interwiki links',cnt,'bytes',tot,'frac',tot/N)
print('foreign title == page title',same,'title bytes',samebytes)
print('langs',len(langs),langs.most_common(15))
cat=sum(len(m.group(0)) for m in re.finditer(rb'\[\[Category:[^\]\n]*\]\]',data))
print('category bytes',cat, cat/N)
red=sum(1 for m in re.finditer(rb'#REDIRECT',data,re.I))
print('redirects',red)
