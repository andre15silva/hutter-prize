#!/usr/bin/env python3
"""Per-component time profile of an L1 run sampled with perf (l1run.sbatch PERF=1).

  l1_profile.py RUN_DIR DEBUG_ELF [--ranges "name:lo-hi,..."] [--detail N] [--tsv FILE]

  RUN_DIR    holds perf_hist.tsv.gz (window, address, samples, period) and
             l1_progress.tsv
  DEBUG_ELF  builds/<name>/cmix.debug of the SAME build: the unstripped image
             with line tables (l1_build.sh DEBUG_ELF=1).  Its code is the code
             that ran, so an address identifies an instruction and
             llvm-symbolizer gives the function it was inlined from.
  --ranges   stream ranges in MB of stream (default: the zones the run covers)
  --detail N also list the N hottest functions per range
  --project  project the ranges to the full stream: hours per component on
             this node and scaled to --ref-hours (default 49.18, the
             compression time of the entry on its reference machine)

Needs llvm-symbolizer-18 on PATH: run inside the container.

Method.  perf samples the cycles counter (user space) at a fixed frequency;
each sample carries the instruction address.  The address is resolved to its
chain of inlined frames (innermost first) and the chain is mapped to a
component by the rules in COMPONENTS below: the innermost frame that belongs
to a component decides; frames of generic helpers and of the dispatching
functions (Predictor::Predict, ::Perceive, Encoder::Encode, the transformer's
layer drivers) are skipped, and a sample that lies in a dispatcher itself
counts as that dispatcher's own glue.  Code that is NOT inlined and is
shared between components (libc memcpy/memset, libm exp/log) cannot be
assigned without call stacks; it is reported as its own line.
Shares are of user-space cycles; s/MB = share x CPU seconds of the range
(l1_progress.tsv: user + system, perf overhead included) per MB of stream.
instr% is the same split for retired instructions, IPC their ratio: a low IPC
marks a component that waits for memory, whose time grows when the node's
caches are contended.
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

WIN = 501070

# (group, component, test) - test gets (function name, file basename); first hit wins.
# Order matters: specific before generic.
def _rules():
    R = []
    def add(group, comp, func=None, file=None):
        R.append((group, comp, re.compile(func) if func else None, re.compile(file) if file else None))
    # --- transformer (src/tf1): not LTO'd, kernels are separate functions
    add('fast-weight head', 'fast-weight head (fw_update/fw_head/fw_apply)', r'fw_(update|head|apply|col_step|topk|probs)|Tf1Engine::Fw|Predictor::Fw')
    add('transformer', 'tf: dense/sparse int4xint8 matmuls', r'dense4_accum|sparse4_accum|qgem[mv]|qsparse4|qdense|relu2q|quant_bias_phase2|qsparse_make_idx|::mm_(f32|add|quant_bias)|proj_add')
    add('transformer', 'tf: windowed attention', r'attn_step|attn_kv_insert|exp_pass|pv_int_pairs|van_row|van_layer|kv_expand|rope_apply|zb_rope')
    add('transformer', 'tf: KDA', r'kda_layer|kimi_layer')
    add('transformer', 'tf: head (unembed softmax, PPMd-prior mix)', r'head_(plm_)?softcap_softmax|RowFloor|prior_quant_raw|prior_f16_to_f32|paket_token_row')
    add('transformer', 'tf: norm+quant', r'rms_norm|quant192_u8|quant64_i8')
    add('transformer', 'tf: depth mixture rows (ArRow)', r'ArRow::|dot192')
    add('transformer', 'tf: embed, mlp driver, engine glue', r'fx2::|transformer::|Tf1Engine|embed_combine', None)
    add('transformer', 'tf: embed, mlp driver, engine glue', None, r'^(model_opt|glue|kda|attn|qmat|kernels|vec_math|tf1_|arena_build|model\.|weights_io|transformer\.h)')
    # --- SEMCACHE and its two end stages (all in predictor.cpp, noinline)
    add('SEMCACHE', 'semcache: lookup/store (SemByteStart)', r'Predictor::SemByteStart|Predictor::SemInit|SemTable|SemOldest|SemPut4|SemPf|SemDotPm1')
    add('SEMCACHE', 'semcache: readout (SemUtByte/SemPredBit/inputs)', r'Predictor::Sem(UtByte|PredBit|SetInput|SetStage1|Append)')
    add('end stages', 'end stage 1 (semcache, SemUt*)', r'Predictor::Sem(UtCorrect|UtLearn|Correct|Learn)|SemUt|SemClamp|SemRng')
    add('end stages', 'end stage 2 (top-1 path, Treff*)', r'Treff')
    add('SEMCACHE', 'semcache: other', r'semantic_cache::|cache_hit::', None)
    add('SEMCACHE', 'semcache: other', None, r'^semantic_cache\.h')
    # --- PPMd
    add('PPMd', 'PPMd', r'PPMD::|ppmd_|ppmd_page::|ppmd_prewarm|ppmd_meta')
    add('PPMd', 'PPMd', None, r'^ppmd')
    # --- BITLSTM, adaptive depth, floor, coder
    add('BITLSTM', 'BITLSTM', r'bit_head::|Predictor::MlAppend|Predictor::MlPath')
    add('BITLSTM', 'BITLSTM', None, r'^bit_head')
    add('adaptive depth', 'adaptive-depth gate', r'adaptive_depth::')
    add('adaptive depth', 'adaptive-depth gate', None, r'^adaptive_depth')
    add('arithmetic coder', 'floor stage', r'floor_stage::')
    add('arithmetic coder', 'floor stage', None, r'^floor_stage')
    # --- mixers
    add('final mixer + SSE', 'final mixer (rows, Bayes term, SSE blend)', r'Predictor::(Ktx\w+|MxsBayMix|EndLearn)|final_mix::|Mixer::Mix\(|Mixer::Perceive\(|Mixer::GetContextData')
    add('final mixer + SSE', 'final mixer (rows, Bayes term, SSE blend)', None, r'^final_mix')
    add('final mixer + SSE', 'SSE', r'SSE::|SSE_sh::')
    add('final mixer + SSE', 'SSE', None, r'^sse\.')
    add('layer-0 mixers', 'layer-0 mixers: forward (bank)', r'MixBankMain|BankFinish|Mixer::Prime|Predictor::Lx1TfConf')
    add('layer-0 mixers', 'layer-0 mixers: update (bank, e2e grad, precond)', r'PerceiveBank|E2EGrad|E2E|mixer_precond::|PerceiveSkip|MetalrSteps')
    add('layer-0 mixers', 'layer-0 input row (MixerInput: stretch, set) + other mixer code', r'^Mixer::|MixerInput::|Sigmoid::|mixer_lr::|mixdecay')
    add('layer-0 mixers', 'layer-0 input row (MixerInput: stretch, set) + other mixer code', None, r'^(mixer|mixer-input|sigmoid|mixer_precond|fx_mixer_lr|byte-mixer)')
    # --- context-model bank
    add('context-model bank', 'fxcm: context maps (lookup, mix, update)', r'fxcmv1::(ContextMap\d|cm_compact|EKMC|RunContextMap|SmallStationaryContextMap|StationaryMap|DirectStateMap|StateMap|sharedstate|cm_state_tables)')
    add('context-model bank', 'fxcm: byte step (parseByte, words, stemmer, sentence ctx)', r'fxcmv1::(parseByte|EnglishStemmer|Word|WordsContext|SentenceContext|ColumnContext|BracketContext|procWord|updateSen|getWT|dosym|decodeWord|decodeCodeWord|setbuf)')
    add('context-model bank', 'fxcm: own mixers + APM', r'fxcmv1::(Mixer1|Mix\b|Mix::|APM|dot_product|train|squash|stretch|clp)')
    add('context-model bank', 'fxcm: match model 2', r'fxcmv1::(MatchModel2|MatchInfo|AddCandidates|HashElementForMatchPositions)')
    add('context-model bank', 'fxcm: other (tables, squash/stretch helpers)', r'fxcmv1::|FXCM::')
    add('context-model bank', 'fxcm: other (tables, squash/stretch helpers)', None, r'^(fxcmv1|context_map_compact)')
    add('context-model bank', 'match models (cmix Match, two channels)', r'^Match::|GrammarMatch::')
    add('context-model bank', 'match models (cmix Match, two channels)', None, r'^(match|grammar-match)\.')
    add('context-model bank', 'direct/indirect/bracket/run models', r'^(Direct|Indirect|Bracket|Nonstationary|RunMap|DirectHash)\b|Indirect<')
    add('context-model bank', 'direct/indirect/bracket/run models', None, r'^(direct|direct-hash|indirect|bracket|nonstationary|run-map|byte-model)\.')
    add('context-model bank', 'word-label model', r'word_label::')
    add('context-model bank', 'word-label model', None, r'^word_label')
    add('context-model bank', 'exclusion model + rules (id_exclude, invariants, isbn)', r'id_exclude::|invariants::|isbn')
    add('context-model bank', 'exclusion model + rules (id_exclude, invariants, isbn)', None, r'^(id_exclude|invariants|isbn_check|char_rate)')
    add('context-model bank', 'context manager (hash contexts for models and mixer selectors)', r'ContextManager::|ContextHash|IndirectHash|IntervalHash|Interval::|Sparse::|BitContext|CombinedContext|BracketContext::|pagectx::')
    add('context-model bank', 'context manager (hash contexts for models and mixer selectors)', None, r'^(context-manager|context-hash|indirect-hash|interval|interval-hash|sparse|bit-context|combined-context|bracket-context|page_contexts)')
    add('context-model bank', 'byte->bit slots (PPMd/transformer/FW rows as bit inputs)', r'Tf1Slot|ByteModel::')
    # --- stream-side automata and everything else
    add('everything else', 'stream automata (metadata/census/alias/prompt/grammar)', r'census_block::|metablock|author_block|alias_|ts_progress|computed_values|text_start|run_mode::|rule_stages|redirect_table|tf_author|timestamp_skip|dict_article|CensusBlockByte|TextStartByte|ObserveKnownBytes|cen_')
    add('everything else', 'stream automata (metadata/census/alias/prompt/grammar)', None, r'^(census|censblock|metablock|author_block|alias|ts_progress|computed_values|text_start|run_mode|rule_stages|redirect_table|b1_interp|timestamp)')
    return R


RULES = _rules()
GROUP_ORDER = ['PPMd', 'transformer', 'fast-weight head', 'SEMCACHE', 'context-model bank', 'layer-0 mixers',
               'final mixer + SSE', 'BITLSTM', 'adaptive depth', 'end stages', 'arithmetic coder',
               'everything else', 'shared libraries (unassigned)']
# Dispatching functions: (pattern, group, name of their own-code bucket).  A
# dispatcher never decides for code inlined into it; a sample in its own
# instructions goes to its bucket.
DISPATCH = [(re.compile(p), g, c) for p, g, c in [
    (r'^Encoder::Encode', 'arithmetic coder', 'arithmetic coder (Encoder::Encode own code)'),
    (r'^Encoder::', 'arithmetic coder', 'arithmetic coder (Encoder::Encode own code)'),
    (r'^Predictor::Predict\(', 'layer-0 mixers', 'layer-0 input row: Predict() own loop over the ~590 inputs'),
    (r'^Predictor::Perceive\(', 'everything else', 'Perceive() own code'),
    (r'^Predictor::(ObserveKnownBit|ObserveTfOnlyByte|Pretrain)', 'everything else', 'Perceive() own code'),
    (r'^(FXCM::(Perceive|PredictHalf)|fxcmv1::(modelPrediction|update|predict_half|Predictor::))',
     'context-model bank', 'fxcm: bit step own code (modelPrediction, update)'),
    (r'^Compress\(|^main$|RunCompression|l1_harness::|hugepage::|AfterStreamByte',
     'everything else', 'coder loop, huge-page collapse, start-up'),
]]


# Inlined frames carry only the unqualified function name (line tables only),
# so code of the fxcm text model (one 6,200-line file) is told apart by the
# line the frame executes.  Ranges follow src/models/fxcmv1.cpp of the baseline.
FXCM_LINES = [
    (561, 822, 'fxcm: own mixers + APM'),                 # Mix, Mixer1, dot_product, train
    (823, 1207, 'fxcm: context maps (lookup, mix, update)'),   # StateMap, RunContextMap, SmallStationaryContextMap
    (1208, 1758, 'fxcm: context maps (lookup, mix, update)'),  # state tables, ContextMap3, ContextMap4
    (1759, 1786, 'fxcm: own mixers + APM'),               # APM
    (1787, 1932, 'fxcm: context maps (lookup, mix, update)'),  # StationaryMap
    (1933, 3445, 'fxcm: byte step (parseByte, words, stemmer, sentence ctx)'),
    (3446, 3544, 'fxcm: context maps (lookup, mix, update)'),  # DirectStateMap
    (3906, 4203, 'fxcm: match model 2'),
    (4204, 5196, 'fxcm: byte step (parseByte, words, stemmer, sentence ctx)'),
    (5197, 5946, 'fxcm: bit step own code (modelPrediction, update)'),
    (5947, 6060, 'fxcm: bit step own code (modelPrediction, update)'),
]


def classify(frames):
    """frames: list of (function, file basename, line), innermost first."""
    own = None
    # the fxcm text model: of its frames, the outermost one that lies in a
    # specific part decides (a context map's mix() with everything inlined
    # into it is context-map time); the per-bit and per-byte drivers only
    # get what nothing more specific claims
    fx = [(fl, ln) for fn, fl, ln in reversed(frames) if fl in ('fxcmv1.cpp', 'context_map_compact.h')]
    if fx:
        driver = None
        for fl, ln in fx:
            if fl == 'context_map_compact.h':
                return 'context-model bank', 'fxcm: context maps (lookup, mix, update)'
            comp = next((c for lo, hi, c in FXCM_LINES if lo <= ln <= hi), None)
            if comp is None:
                continue
            if ln >= 4204:          # parseByte, modelPrediction, update, predict_half
                driver = driver or comp
                continue
            return 'context-model bank', comp
        return 'context-model bank', driver or 'fxcm: other (tables, squash/stretch helpers)'
    for fn, fl, ln in reversed(frames):          # outermost first
        d = next(((g, c) for rx, g, c in DISPATCH if rx.search(fn)), None)
        if d is not None:
            own = d
            continue
        for group, comp, rf, rfile in RULES:
            if (rf.search(fn) if rf is not None else rfile.search(fl)):
                return group, comp
    if own is not None:
        return own
    fn = frames[-1][0] if frames else '?'
    if re.search(r'LogCore|ExpCore|Exp2Core|^exp2?f?$|^logf?$|^tanhf?$|^powf?$|detmath|Log2|log1p', fn):
        return 'shared libraries (unassigned)', 'own exp/log (detmath), callers not known'
    return 'everything else', 'unclassified: ' + fn[:60]


def symbolize(addrs, elf):
    out = {}
    if not addrs:
        return out
    p = subprocess.run(['llvm-symbolizer-18', '--obj=' + elf, '--inlines', '--output-style=JSON'],
                       input='\n'.join(addrs) + '\n', stdout=subprocess.PIPE, universal_newlines=True, check=True)
    for line in p.stdout.splitlines():
        if not line.startswith('{'):
            continue
        j = json.loads(line)
        fr = [(s.get('FunctionName') or '?', os.path.basename(s.get('FileName') or ''), int(s.get('Line') or 0))
              for s in j.get('Symbol', [])]
        out[j['Address'].lower()] = fr or [('?', '', 0)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run'); ap.add_argument('elf')
    ap.add_argument('--ranges'); ap.add_argument('--detail', type=int, default=0)
    ap.add_argument('--tsv'); ap.add_argument('--project', action='store_true')
    ap.add_argument('--ref-hours', type=float, default=49.18)
    a = ap.parse_args()

    # checkpoints -> cpu seconds per 0.1 % window
    cps = []
    with open(os.path.join(a.run, 'l1_progress.tsv')) as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.rstrip('\n').split('\t')
            if p[5] in ('c', 's', 'e'):
                cps.append((int(p[0]), int(p[1]), float(p[2])))
    wstart = cps[::10]            # window w starts at wstart[w]
    last = cps[-1]
    def cpu_at(pos):
        # linear interpolation between checkpoints
        lo = max((c for c in cps if c[0] <= pos), key=lambda c: c[0])
        hi = min((c for c in cps if c[0] >= pos), key=lambda c: c[0], default=lo)
        if hi[0] == lo[0]:
            return lo[2]
        return lo[2] + (hi[2] - lo[2]) * (pos - lo[0]) / (hi[0] - lo[0])
    def out_at(pos):
        lo = max((c for c in cps if c[0] <= pos), key=lambda c: c[0])
        return lo[1]

    hist = defaultdict(dict)      # window -> key -> cycles (sum of sample periods)
    hins = defaultdict(dict)      # window -> key -> instructions
    keys = set()
    with gzip.open(os.path.join(a.run, 'perf_hist.tsv.gz'), 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.rstrip('\n').split('\t')
            if len(p) == 4:       # older reducer: cycles only
                w, key, n, per = p
                ev = 'cycles'
            else:
                w, ev, key, n, per = p
            h = hist if ev == 'cycles' else hins
            h[int(w)][key] = h[int(w)].get(key, 0) + int(per)
            keys.add(key)
    addrs = sorted(k for k in keys if not k.startswith('dso:'))
    sym = symbolize(['0x' + k for k in addrs], a.elf)
    cls = {}
    for k in keys:
        if k.startswith('dso:'):
            cls[k] = ('shared libraries (unassigned)', k[4:], k[4:])
        else:
            fr = sym.get('0x' + k.lower().lstrip('0'), None) or sym.get('0x' + k.lower(), [('?', '', 0)])
            g, c = classify(fr)
            cls[k] = (g, c, fr[-1][0])

    if a.ranges:
        ranges = []
        for part in a.ranges.split(','):
            name, r = part.rsplit(':', 1)
            lo, hi = r.split('-')
            ranges.append((name, int(float(lo) * 1e6), int(float(hi) * 1e6)))
    else:
        ranges = [('metadata block', 0, 3_740_000), ('census metadata block', 3_740_000, 13_023_914),
                  ('text start', 13_023_914, 15_282_095), ('redirect block', 15_282_095, 18_930_000),
                  ('articles', 18_930_000, last[0])]
        ranges = [(n, lo, min(hi, last[0])) for n, lo, hi in ranges if lo < last[0]]

    tsv_rows = []
    proj = []     # (range name, MB measured, cpu s, {group: share}, {(group, comp): share})
    summary = {}
    for name, lo, hi in ranges:
        w0 = round(lo / WIN); w1 = round(hi / WIN)       # windows [w0, w1)
        if w1 <= w0:
            continue
        lo_b, hi_b = w0 * WIN, min(w1 * WIN, last[0])
        cpu = cpu_at(hi_b) - cpu_at(lo_b)
        comp = defaultdict(int); grp = defaultdict(int); fun = defaultdict(int)
        icomp = defaultdict(int); igrp = defaultdict(int)
        total = itotal = 0
        for w in range(w0, w1):
            for k, per in hist.get(w, {}).items():
                g, c, f = cls[k]
                comp[(g, c)] += per; grp[g] += per; fun[(g, f)] += per; total += per
            for k, per in hins.get(w, {}).items():
                g, c, f = cls[k]
                icomp[(g, c)] += per; igrp[g] += per; itotal += per
        if not total:
            continue
        mb = (hi_b - lo_b) / 1e6
        print(f"\n=== {name}: stream {lo_b / 1e6:.2f}-{hi_b / 1e6:.2f} MB ({mb:.2f} MB), "
              f"{cpu:.0f} CPU s = {cpu / 3600:.4f} h, {cpu / 3600 / mb:.5f} h/MB, "
              f"{8 * (out_at(hi_b) - out_at(lo_b)) / (hi_b - lo_b):.4f} bits/B, "
              f"sampled {total:.3e} cycles, {itotal:.3e} instructions"
              + (f", IPC {itotal / total:.2f}" if itotal else "") + " ===")
        print(f"{'component':72s} {'cycles%':>8s} {'s/MB':>8s} {'instr%':>8s} {'IPC':>6s}")
        def line(label, v, iv):
            sh = v / total
            ish = f"{100 * iv / itotal:8.2f}" if itotal else f"{'':8s}"
            ipc = f"{iv / v:6.2f}" if itotal and v else f"{'':6s}"
            print(f"{label:72s} {100 * sh:8.2f} {sh * cpu / mb:8.2f} {ish} {ipc}")
        for g in GROUP_ORDER + sorted(set(grp) - set(GROUP_ORDER)):
            if g not in grp:
                continue
            line(g, grp[g], igrp.get(g, 0))
            for (gg, c), v in sorted(comp.items(), key=lambda kv: -kv[1]):
                if gg != g:
                    continue
                if v / total >= 0.0005:
                    line("    " + c, v, icomp.get((gg, c), 0))
                tsv_rows.append((name, g, c, v, v / total, v / total * cpu, icomp.get((gg, c), 0), mb))
        proj.append((name, lo_b, hi_b, cpu, {g: v / total for g, v in grp.items()},
                     {k: v / total for k, v in comp.items()}))
        if a.detail:
            print(f"  hottest functions (outermost symbol):")
            for (g, f), v in sorted(fun.items(), key=lambda kv: -kv[1])[:a.detail]:
                print(f"    {100 * v / total:6.2f}  {g:22s} {f[:90]}")
    if a.project and proj:
        # Full-stream projection.  Zones before the articles are complete in the
        # run; the profile and the cost per MB of the LAST range (article text)
        # stand for everything behind it (articles, calendar block, census,
        # image, Wikipedia: and disambiguation pages) - an assumption.
        N = 501062281
        last_name, llo, lhi, lcpu, lgrp, lcomp = proj[-1]
        hours = defaultdict(float); chours = defaultdict(float)
        zone_h = []
        for name, lo, hi, cpu, g, c in proj[:-1]:
            zone_h.append((name, (hi - lo) / 1e6, cpu / 3600))
            for k, v in g.items():
                hours[k] += v * cpu / 3600
            for k, v in c.items():
                chours[k] += v * cpu / 3600
        rest_mb = (N - llo) / 1e6
        rest_h = lcpu / 3600 / ((lhi - llo) / 1e6) * rest_mb
        zone_h.append((last_name + " profile x rest of stream", rest_mb, rest_h))
        for k, v in lgrp.items():
            hours[k] += v * rest_h
        for k, v in lcomp.items():
            chours[k] += v * rest_h
        tot = sum(hours.values())
        ref = a.ref_hours
        print(f"\n=== projection to the full stream (coder only; start-up, dictionary and preprocessing excluded) ===")
        for name, mb, h in zone_h:
            print(f"  {name:55s} {mb:8.2f} MB  {h:7.3f} h on this node  ({h / mb:.4f} h/MB)")
        print(f"  total {tot:.2f} h on this node at this load; scaled to {ref:.2f} h (reference machine of the entry)")
        print(f"{'component':72s} {'%':>7s} {'h (node)':>9s} {'h (ref)':>8s}")
        for g in GROUP_ORDER + sorted(set(hours) - set(GROUP_ORDER)):
            if g not in hours:
                continue
            print(f"{g:72s} {100 * hours[g] / tot:7.2f} {hours[g]:9.2f} {hours[g] / tot * ref:8.2f}")
            for (gg, c), v in sorted(chours.items(), key=lambda kv: -kv[1]):
                if gg == g and v / tot >= 0.001:
                    print(f"    {c:68s} {100 * v / tot:7.2f} {v:9.2f} {v / tot * ref:8.2f}")
    if a.tsv:
        with open(a.tsv, 'w') as f:
            f.write("range\tgroup\tcomponent\tcycles\tshare\tcpu_s\tinstructions\tstream_mb\n")
            for r in tsv_rows:
                f.write("%s\t%s\t%s\t%d\t%.6f\t%.2f\t%d\t%.3f\n" % r)


if __name__ == '__main__':
    main()
