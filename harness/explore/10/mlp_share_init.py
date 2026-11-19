#!/usr/bin/env python3
"""Slot 10: start state for an MLP weight-sharing arm of the real transformer.

The upstream trainer (pysrc/model.py) builds n_mlps = max(mlp_weight_sharing_pattern)+1 MLP modules and gives
layer l the module pattern[l]; its state dict then lists the shared tensors under every layer name, and
load_state_dict writes each name into the same tensor (the last one wins).  This script writes a state dict in which
all names of one shared MLP hold the same tensor:

  mode first   : the MLP of the first layer of each group, unchanged
  mode align   : the MLPs of a group are aligned to the first one by a permutation of hidden units
                 (greedy matching on cosine similarity of [up row | down column]) and then averaged

  python -I mlp_share_init.py IN.tch OUT.tch --pattern 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7 --mode align --meta OUT.json
"""
import argparse, json

import numpy as np
import torch


def greedy_match(c):
    """perm[i] = column matched to row i; greedy on descending similarity (no scipy in the env)."""
    n = c.shape[0]
    order = np.argsort(-c, axis=None)
    perm = -np.ones(n, dtype=np.int64); used = np.zeros(n, dtype=bool); done = 0
    for idx in order:
        i, j = divmod(int(idx), n)
        if perm[i] < 0 and not used[j]:
            perm[i] = j; used[j] = True; done += 1
            if done == n: break
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--pattern', required=True)
    ap.add_argument('--mode', choices=('first', 'align'), default='align')
    ap.add_argument('--meta')
    a = ap.parse_args()
    pat = [int(x) for x in a.pattern.split(',')]
    sd = torch.load(a.inp, map_location='cpu', weights_only=True)
    n_layers = 1 + max(int(k.split('.')[1]) for k in sd if k.startswith('blocks.'))
    assert len(pat) == n_layers, (len(pat), n_layers)
    meta = {'pattern': pat, 'mode': a.mode, 'groups': {}}
    for g in sorted(set(pat)):
        layers = [l for l, p in enumerate(pat) if p == g]
        ref = layers[0]
        U = [sd[f'blocks.{ref}.mlp.up.weight'].float()]
        D = [sd[f'blocks.{ref}.mlp.down.weight'].float()]
        sims = []
        for l in layers[1:]:
            u, d = sd[f'blocks.{l}.mlp.up.weight'].float(), sd[f'blocks.{l}.mlp.down.weight'].float()
            if a.mode == 'align':
                f_ref = torch.cat([U[0], D[0].T], 1); f = torch.cat([u, d.T], 1)
                f_ref = f_ref / f_ref.norm(dim=1, keepdim=True).clamp_min(1e-8)
                f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-8)
                c = (f_ref @ f.T).numpy()
                perm = greedy_match(c)
                sims.append(float(c[np.arange(len(perm)), perm].mean()))
                perm = torch.from_numpy(perm)
                U.append(u[perm]); D.append(d[:, perm])
        up = torch.stack(U).mean(0) if a.mode == 'align' else U[0]
        down = torch.stack(D).mean(0) if a.mode == 'align' else D[0]
        for l in layers:
            sd[f'blocks.{l}.mlp.up.weight'] = up.to(sd[f'blocks.{l}.mlp.up.weight'].dtype).clone()
            sd[f'blocks.{l}.mlp.down.weight'] = down.to(sd[f'blocks.{l}.mlp.down.weight'].dtype).clone()
        meta['groups'][g] = {'layers': layers, 'mean_matched_cosine': sims}
        print(g, layers, 'matched cosine', ['%.3f' % s for s in sims], flush=True)
    uniq = len(set(pat)); per = sum(sd[f'blocks.0.mlp.{n}.weight'].numel() for n in ('up', 'down'))
    meta['mlp_params_removed'] = (n_layers - uniq) * per
    print('MLP parameters removed from the container:', meta['mlp_params_removed'])
    torch.save(sd, a.out)
    if a.meta:
        json.dump(meta, open(a.meta, 'w'), indent=1)


if __name__ == '__main__':
    main()
