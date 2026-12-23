"""Checks the study that to_v06.py wrote against the 0.5 study and the transform files.

    check_v06.py STUDY OUT SCHEMAS [--lists OLD NEW]
    STUDY, OUT  as for to_v06.py;  SCHEMAS  folder "schemas" of https://github.com/ome/ngff-spec, tag 0.6
    --lists     the folders with sha256sums.txt of check_study.py for STUDY and for OUT; without it only names, sizes and file identity are compared

1. Files: same names; everything except the zarr.json of groups, and the texts, has the same size and SHA-256.
2. Metadata: valid against the 0.6 schemas (the strict ones too), and the rules of the text of the specification that a schema cannot hold.
3. Everything of the 0.5 metadata is still there with the same value: undone, the new metadata is the old one.
4. Transforms: the same numbers as OMEZarr06Affine, and points sent through the metadata, for every level, land where AffinePixel sends them (within 0.01 um).
"""
import argparse, glob, json, os, sys
import numpy as np
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from to_v06 import OWN, RAW, SUB, base, image_of
SITE = 'https://ngff.openmicroscopy.org/0.6/schemas/'


def matrix(t, n):
    m = np.eye(n + 1)
    if t['type'] == 'scale': m[range(n), range(n)] = t['scale']
    elif t['type'] == 'translation': m[:n, n] = t['translation']
    elif t['type'] == 'affine': m[:n] = t['affine']
    elif t['type'] == 'sequence':
        for q in t['transformations']: m = matrix(q, n) @ m
    else: assert t['type'] == 'identity', t['type']
    return m


def rules(o, folder):
    """rules in the text of the specification"""
    for m in o['multiscales']:
        S = {s['name']: s['axes'] for s in m['coordinateSystems']}; assert len(S) == len(m['coordinateSystems']), 'names of systems'; size = [json.load(open(f"{folder}/{d['path']}/zarr.json")) for d in m['datasets']]
        n = len(size[0]['shape']); assert all(len(q['shape']) == n and q['data_type'] == size[0]['data_type'] for q in size), 'levels'; assert all(len(a) == n for a in S.values()), 'number of axes'
        assert all(p >= q for a, b in zip(size, size[1:]) for p, q in zip(a['shape'], b['shape'])), 'order of levels'
        for a in S.values(): assert len({x['name'] for x in a}) == n and [x['name'] for x in a] == size[0]['dimension_names'] and [x['type'] for x in a] == ['channel'] * (n - 2) + ['space'] * 2, 'axes'
        for d in m['datasets']: t, = d['coordinateTransformations']; assert t['input'] == {'path': d['path']} and t['output'] == {'name': OWN}, 'ends of a level'
        T = m.get('coordinateTransformations', []); assert all(t['input'] == {'name': OWN} and set(t['output']) == {'name'} for t in T) and {OWN, *(t['output']['name'] for t in T)} == set(S), 'systems not linked'


def undo(doc):
    o = doc['attributes']['ome']; assert o['version'] == '0.6'; o['version'] = '0.5'
    for m in o.get('multiscales', []):
        m['axes'] = m.pop('coordinateSystems')[0]['axes']; m.pop('coordinateTransformations', None); assert set(m.pop('metadata')) == {'description'}
        for d in m['datasets']: t, = d['coordinateTransformations']; d['coordinateTransformations'] = t['transformations'] if t['type'] == 'sequence' else [{k: t[k] for k in ('type', 'scale')}]
    if 'image-label' in o: o['image-label']['version'] = '0.5'
    return doc


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('out'); A.add_argument('schemas'); A.add_argument('--lists', nargs=2); a = A.parse_args(); S, O = a.study.rstrip('/'), a.out.rstrip('/'); bad = 0
    def say(what, n, wrong):
        global bad; wrong = list(wrong); bad += len(wrong); print(f'{what}: {n} checked, {len(wrong)} problems', *wrong[:5], flush=True)
    walk = lambda r: {os.path.relpath(os.path.join(d, f), r) for d, _, ff in os.walk(r) for f in ff} - {'dandiset.yaml'}
    old, new = walk(S), walk(O); stores = {os.path.dirname(p)[:p.index('.ome.zarr') + 9] for p in new if '.ome.zarr/' in p}; want = {p for p in old if '.ome.zarr/' not in p or p[:p.index('.ome.zarr') + 9] in stores}; say('names of files', len(want), want ^ new)
    G = {p for p in new if p.endswith('zarr.json') and json.load(open(f'{O}/{p}'))['node_type'] == 'group'}; same = {p for p in new - G if os.path.samefile(f'{S}/{p}', f'{O}/{p}')}; texts = sorted(new - G - same); assert not [p for p in texts if '.ome.zarr/' in p], 'a file of an OME-Zarr is not linked'
    say('files that are the same file as in the 0.5 study', len(same), []); print(f'new: {len(G)} zarr.json, {sum(os.path.getsize(f"{O}/{p}") for p in G)} bytes (0.5: {sum(os.path.getsize(f"{S}/{p}") for p in G)}); {len(texts)} texts: {texts}')
    if a.lists: x, y = (dict(reversed(l.rstrip('\n').split('  ', 1)) for l in open(f + '/sha256sums.txt')) for f in a.lists); say('SHA-256 against the list of the 0.5 study', len(same), {p for p in same if x[p] != y[p]} | set(x) ^ set(y))

    R = Registry().with_resources([(j['$id'], Resource.from_contents(j)) for j in (json.load(open(f)) for f in glob.glob(a.schemas + '/*.schema'))]); V = {k: Draft202012Validator({'$ref': f'{SITE}{k}.schema'}, registry=R) for k in ('image', 'strict_image', 'label', 'strict_label', 'ome_zarr')}
    ome, wrong, back = {}, [], []
    for p in sorted(G):
        doc = json.load(open(f'{O}/{p}')); o = doc['attributes']['ome']; ome[p] = json.loads(json.dumps(o)); kinds = [] if 'multiscales' not in o else ['image', 'strict_image'] + ['label', 'strict_label'] * ('image-label' in o)
        e = [f'{k}: {q.message[:200]}' for k in kinds for q in V[k].iter_errors(doc['attributes'])]
        try: assert o['version'] == '0.6'; rules(o, os.path.dirname(f'{O}/{p}')) if kinds else None
        except AssertionError as q: e.append(str(q))
        wrong += [(p, e)] if e else []; back += [] if undo(doc) == json.load(open(f'{S}/{p}')) else [p]
    say(f"schemas and rules of 0.6, {sum('multiscales' in o for o in ome.values())} multiscales", len(G), wrong); say('undone equals the 0.5 metadata', len(G), back)

    X = {base(x['SourceImage']): x for x in (json.load(open(f)) for f in glob.glob(f'{S}/derivatives/bfdf/{SUB}/micr/*_xfm.json'))}; targets = {base(x['TargetImage']) for x in X.values() if 'OMEZarr06Affine' in x}; wrong, far, count, points = [], 0, {}, 0
    for p, o in ome.items():
        if 'multiscales' not in o: continue
        store = p[:p.index('.ome.zarr') + 9]; im = image_of(store); x = X.get(im, {}); m = o['multiscales'][0]; n = len(m['coordinateSystems'][0]['axes']); T = m.get('coordinateTransformations', []); kind = T[0]['type'] if T else 'none'; key = ('region map' if 'image-label' in o else 'image', kind); count[key] = count.get(key, 0) + 1
        expect = 'affine' if 'OMEZarr06Affine' in x else 'identity' if im in targets else 'none'; ok = kind == expect and len(T) < 2; shape = json.load(open(f'{S}/{RAW}{im}.ome.zarr/0/zarr.json'))['shape'][1:]
        if kind != 'none': ok &= m['coordinateSystems'][1]['name'] == (base(x['TargetImage']) if x else im)
        if kind == 'affine': ok &= T[0]['affine'] == (x['OMEZarr06Affine'] if n == 3 else [r[1:] for r in x['OMEZarr06Affine'][1:]])
        um = json.load(open(f'{S}/{RAW}{im}.json'))['PixelSize'][0]; ds = m['datasets']
        for i, d in enumerate(ds):                                                 # the same places of the image, as pixels of this level: level 0 of a region map has 32 x 32 image pixels in one
            f = 2**i if n == 3 else 32 * 2**i; c = 0 if n == 3 else 15.5; k = np.random.default_rng(1).uniform(0, 1, (20, 2)) * shape; lev = np.zeros((n + 1, 20)); lev[n - 2:n] = ((k - c) / f).T; lev[n] = 1
            got = matrix(d['coordinateTransformations'][0], n) @ lev; true = (k * um).T
            if kind == 'affine': got = matrix(T[0], n) @ got; M = np.array(x['AffinePixel']); true = ((M[:, :2] @ k[:, ::-1].T + M[:, 2:]) * x['TargetPixelSizeMicrometer'])[::-1]
            r = np.abs(got[n - 2:n] - true).max(); far = max(far, r); points += 20; ok &= r < 0.01
        wrong += [] if ok else [p]
    say(f'transforms {sorted(count.items())}, {points} points, largest difference {far:.5f} um', sum(count.values()), wrong)
    print('No problem found.' if not bad else f'{bad} problems'); sys.exit(bad > 0)
