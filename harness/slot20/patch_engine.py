"""Patch src/tf1/opt/model_opt.cpp of a copy of cmix-neif-2.0: per-layer attention window
(g_win_l) and a counter of attended slots per window layer (g_attn_n).  Slot 20."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """    const int slot = static_cast<int>(tj % WIN);
    const int64_t nn = tj + 1;
"""
new = """    const int Wl = g_win_l[vi];
    const int slot = static_cast<int>(tj % Wl);
    const int64_t nn = (Wl < WIN) ? std::min<int64_t>(tj + 1, Wl) : tj + 1;
    if (!kv_only) g_attn_n[vi] += std::min<int64_t>(nn, WIN);
"""
assert s.count(old) == 1, "van_row anchor"
s = s.replace(old, new)
anchor = "namespace opt {\n\nnamespace {\nconstexpr int V = 208"
assert s.count(anchor) == 1, "namespace anchor"
s = s.replace(anchor, anchor.replace("namespace {\n", "int g_win_l[4] = {ATTN_WIN, ATTN_WIN, ATTN_WIN, ATTN_WIN};\nlong long g_attn_n[4] = {0, 0, 0, 0};\n\nnamespace {\n"))
# attention skip threshold (runtime, 0 = exact as shipped)
assert s.count("pre, 0.0f);") == 4, "skip anchor"
s = s.replace("pre, 0.0f);", "pre, g_skip_thr);")
s = s.replace("long long g_attn_n[4] = {0, 0, 0, 0};\n", "long long g_attn_n[4] = {0, 0, 0, 0};\nfloat g_skip_thr = 0.0f;\n", 1)
assert "float g_skip_thr" in s
open(p, "w").write(s)
print("patched", p)
