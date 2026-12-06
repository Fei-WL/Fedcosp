#!/usr/bin/env python
import json, os, numpy as np
base = 'outputs/v2/setting1_m'
groups = {'CWRU': ['Client1','Client2','Client3','Client4'],
          'SEU': ['Client5','Client6'],
          'SDUST': ['Client7','Client8','Client9'],
          'HUST': ['Client10','Client11','Client12','Client13','Client14']}

def src_macro(path, method='ours_0shot_route'):
    d = json.load(open(path, encoding='utf-8'))['per_client'][method]
    src = {}
    for g, cids in groups.items():
        vals = {k: [] for k in ('all','seen','unseen')}
        for cid in cids:
            v = d.get(cid)
            if not v: continue
            for k in vals:
                if v.get(k) is not None: vals[k].append(v[k])
        if vals['all']: src[g] = {k: float(np.mean(v)) for k,v in vals.items() if v}
    return {k: round(float(np.mean([src[g][k] for g in src if k in src[g]])),4) for k in ('all','seen','unseen')}, src

runs = [('local_only','M_base_local_zs.json'),
        ('FedBN+private head','M_bl_shared_zs.json'),
        ('FedProx','M_bl_fedprox_zs.json'),
        ('FedProto 2022','M_bl_fedproto_zs.json'),
        ('FedTGP 2024','M_bl_fedtgp_zs.json'),
        ('FedGP 2026','M_bl_fedgp_zs.json'),
        ('FedSC 2025','M_bl_fedsc_zs.json'),
        ('ours CL-peer donor-only','M_cl_peer_w03_zs_donor.json'),
        ('ours CL-peer hybrid','M_cl_peer_w03_zs_hybrid.json')]
print('%-26s %-28s %s' % ('method','client-mean all/seen/unseen','source-macro all/seen/unseen'))
for name, f in runs:
    d = json.load(open(os.path.join(base,f), encoding='utf-8'))['summary']['ours_0shot_route']
    m, src = src_macro(os.path.join(base,f))
    print('%-26s %.4f / %.4f / %.4f      %.4f / %.4f / %.4f' % (
        name, d['all'], d['seen'], d['unseen'] if d['unseen'] is not None else -1,
        m['all'], m['seen'], m['unseen'] if m['unseen'] is not None else -1))
print()
print('per-source (all/unseen):')
for name, f in runs:
    _, src = src_macro(os.path.join(base,f))
    print('%-26s' % name, {g: (round(src[g].get('all',0),3), round(src[g].get('unseen',0),3)) for g in src})
