"""Slot 36: exact byte deltas of L1 runs against the baseline stream_rate.tsv, split by zone.
Usage: python3 scan_table.py STREAM_RATE_TSV RUN_DIR...   (each RUN_DIR holds l1_progress.tsv)"""
import sys, os
ref = {}
cum = 0
for line in open(sys.argv[1]):
    if line.startswith('#') or line.startswith('from'): continue
    f = line.split('\t'); cum += int(f[2]); ref[int(f[1])] = cum
ZM, ZT = 13_020_000, 18_930_000   # metadata end, text-start end (approx; nearest window end used)
def at(d, x):
    ks = [k for k in d if k <= x]; k = max(ks); return k, d[k]
print("variant\tlast_pos\td_meta_B\td_textstart_B\td_articles_B\tart_MB\td_art_%\tart_B_per_MB\tfull_extrap_KB(x482MB art)")
for rd in sys.argv[2:]:
    run = {}
    for line in open(os.path.join(rd, 'l1_progress.tsv')):
        if line.startswith('#'): continue
        f = line.split('\t'); pos, out = int(f[0]), int(f[1])
        if pos in ref: run[pos] = out
    if not run: print(os.path.basename(rd.rstrip('/')), 'no window ends'); continue
    last = max(run)
    km, _ = at(run, ZM); kt, _ = at(run, ZT)
    dm = run[km] - ref[km]; dt = run[kt] - ref[kt] - dm; da = run[last] - ref[last] - dm - dt
    art_mb = (last - kt) / 1e6
    base_art = ref[last] - ref[kt]
    print(f"{os.path.basename(rd.rstrip('/'))}\t{last}\t{dm:+d}\t{dt:+d}\t{da:+d}\t{art_mb:.2f}\t{100*da/base_art if base_art else 0:+.3f}\t{da/art_mb if art_mb else 0:+.0f}\t{(dm+dt+da/art_mb*482 if art_mb else 0)/1e3:+.1f}")
