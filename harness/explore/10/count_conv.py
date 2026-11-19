#!/usr/bin/env python3
"""Slot 10: exact count of unit-conversion numbers in enwik9 that a fixed rule reproduces from the number in
front of them.  Pattern: <A> <unit1> ( <B> <unit2>   (also ' or ', '/'), separators ' ', '&amp;nbsp;', '-'.
B is 'derivable' if B == A*f rounded to the decimals B is written with (half-up or half-even),
'near' if off by one unit in the last place.  Census pages ('As of the [[census]]') are counted apart.
Usage: python -I count_conv.py enwik9 out.tsv
"""
import re, sys, collections
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_DOWN

U = {}
def add(names, dim, f):
    for n in names: U[n] = (dim, f if f in ('C','F') else Decimal(str(f)))
add(['km','kilometres','kilometers','kilometre','kilometer'], 'L', 1000)
add(['m','metres','meters','metre','meter'], 'L', 1)
add(['cm','centimetres','centimeters'], 'L', '0.01')
add(['mm','millimetres','millimeters'], 'L', '0.001')
add(['mi','miles','mile'], 'L', '1609.344')
add(['ft','feet','foot','ft.'], 'L', '0.3048')
add(['in','inches','inch','in.'], 'L', '0.0254')
add(['yd','yards','yard'], 'L', '0.9144')
add(['nmi','nautical miles'], 'L', 1852)
add(['km²','km2','km&amp;sup2;','km&sup2;','sq km','square kilometres','square kilometers'], 'A', 1000000)
add(['sq mi','mi²','mi2','mi&amp;sup2;','square miles','square mile'], 'A', '2589988.110336')
add(['m²','m2','m&amp;sup2;','square metres','square meters'], 'A', 1)
add(['sq ft','ft²','ft2','square feet'], 'A', '0.09290304')
add(['ha','hectares','hectare'], 'A', 10000)
add(['acres','acre'], 'A', '4046.8564224')
add(['kg','kilograms','kilogrammes'], 'M', 1)
add(['lb','lbs','pounds','pound'], 'M', '0.45359237')
add(['g','grams'], 'M', '0.001')
add(['oz','ounces'], 'M', '0.028349523125')
add(['tonnes','tonne','t'], 'M', 1000)
add(['km/h','kph','km/hr'], 'V', '0.2777777777777777777777777778')
add(['mph','miles per hour'], 'V', '0.44704')
add(['knots','kn','kt'], 'V', '0.5144444444444444444444444444')
add(['m/s'], 'V', 1)
add(['ft/s'], 'V', '0.3048')
add(['L','litres','liters','l'], 'Vo', '0.001')
add(['US gal','gallons','gal'], 'Vo', '0.003785411784')
add(['m³','m3','cubic metres','cubic meters'], 'Vo', 1)
add(['cu ft','cubic feet','ft³'], 'Vo', '0.028316846592')
add(['cu in','cubic inches','in³'], 'Vo', '0.000016387064')
add(['cc','cm³','cm3'], 'Vo', '0.000001')
add(['hp','horsepower','bhp','shp'], 'P', '745.69987158227022')
add(['kW','kw'], 'P', 1000)
add(['PS'], 'P', '735.49875')
add(['°C','&amp;deg;C','&deg;C','degrees Celsius','° C','ºC'], 'T', 'C')
add(['°F','&amp;deg;F','&deg;F','degrees Fahrenheit','° F','ºF'], 'T', 'F')
names = sorted(U, key=len, reverse=True)
unit_re = '|'.join(re.escape(n) for n in names)
num = r'(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)'
sep = r'(?: |&amp;nbsp;|-|)'
pat = re.compile(num + sep + r'(?:\[\[[^\]|]*\|)?(' + unit_re + r')(?:\]\])?' + r'(?=[\s\)\],.;:|/])'
                 + r'(\s*(?:\(|or |/ ?|= ?)\s*(?:about |approx\. |approximately |c\. |~)?)' + num + sep
                 + r'(?:\[\[[^\]|]*\|)?(' + unit_re + r')(?![A-Za-z])')

def val(s): return Decimal(s.replace(',', ''))
def decs(s):
    s = s.replace(',', '')
    return len(s.split('.')[1]) if '.' in s else 0
def conv(a, u1, u2):
    d1, f1 = U[u1]; d2, f2 = U[u2]
    if d1 != d2 or f1 == f2: return None
    if d1 == 'T':
        if f1 == 'C': return a * Decimal(9) / Decimal(5) + 32
        return (a - 32) * Decimal(5) / Decimal(9)
    return a * f1 / f2

stats = collections.Counter()
digits = collections.Counter()
pairs = collections.Counter()
with open(sys.argv[1], 'rb') as fh:
    data = fh.read().decode('utf-8', 'replace')
pages = data.split('<page>')
for pg in pages:
    zone = 'census' if 'As of the [[census]]' in pg else 'other'
    for m in pat.finditer(pg):
        A, u1, mid, B, u2 = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        try:
            c = conv(val(A), u1, u2)
        except Exception:
            c = None
        if c is None: continue
        b = val(B); d = decs(B); q = Decimal(1).scaleb(-d)
        nd = sum(ch.isdigit() for ch in B)
        cands = {c.quantize(q, rounding=r) for r in (ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_DOWN)}
        sig = len(B.replace(',', '').replace('.', '').lstrip('0'))
        if c != 0 and sig > 0:
            e = c.adjusted() - sig + 1
            cands.add(c.quantize(Decimal(1).scaleb(e), rounding=ROUND_HALF_UP))
        # significant-figure rounding of the computed value to the number of significant digits of B
        if b in cands: k = 'exact'
        elif any(abs(b - x) <= q for x in cands): k = 'near'
        else: k = 'other'
        stats[(zone, k)] += 1; digits[(zone, k)] += nd
        if zone == 'other': pairs[(U[u1][0], k)] += 1
with open(sys.argv[2], 'w') as o:
    o.write('zone\tkind\tinstances\tdigits_of_B\n')
    for key in sorted(stats):
        o.write(f'{key[0]}\t{key[1]}\t{stats[key]}\t{digits[key]}\n')
    o.write('\n#dim\tkind\tinstances (non-census)\n')
    for key in sorted(pairs):
        o.write(f'#{key[0]}\t{key[1]}\t{pairs[key]}\n')
print(open(sys.argv[2]).read())
