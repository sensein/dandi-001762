"""OME-Zarr 0.5 -> 0.6 for the finished study: writes new metadata, never touches a pixel file.

    to_v06.py STUDY OUT [--text FOLDER] [--only REGEX]
    STUDY   the study as uploaded (0.5); only read
    OUT     new folder: every file is a hard link to STUDY, except the zarr.json of groups and the files of FOLDER, which are new files
    FOLDER  README files and other texts that replace those of STUDY, with the same paths
    REGEX   only OME-Zarr whose path matches, for a trial

Each image gets a coordinate system "physical": pixel number times pixel size, the center of the first pixel is (0, 0), as before.
A bright-field image with a transform for the whole slide (OMEZarr06Affine in derivatives/bfdf) also gets the system of its dark-field image, named like that
image, and the transform into it. The dark-field image has the same system, equal to its "physical". Region maps get what their image has, without the color axis.

Do not edit a file in OUT: all but the new ones are the same files as in STUDY.
"""
import argparse, copy, glob, json, os, re, sys
SUB = 'sub-MR243'; OWN = 'physical'; RAW = f'rawbids/{SUB}/micr/'
base = lambda p: os.path.basename(p).removesuffix('.ome.zarr')


def links(study):
    """{image: (name of the shared system, 3 x 4 matrix, or None for the dark-field image itself)}"""
    L = {}
    for f in sorted(glob.glob(f'{study}/derivatives/bfdf/{SUB}/micr/*_xfm.json')):
        x = json.load(open(f))
        if 'OMEZarr06Affine' in x: bf, df = base(x['SourceImage']), base(x['TargetImage']); L[bf] = df, x['OMEZarr06Affine']; L[df] = df, None      # section 53 has a transform for one half only: not here
    return L


def image_of(store):
    """the image that a region map belongs to"""
    n = re.sub(r'_seg-.*', '', base(store)); m = re.search('_acq-(BF|DF)', n); return n.replace(m[0], '') + '_' + m[1] if m else n + '_BF' if '_seg-' in store else n


def multiscale(m, link, levels):
    m = copy.deepcopy(m); axes = m.pop('axes'); name = m.pop('name'); sets = m.pop('datasets'); old = m.pop('coordinateTransformations', None); assert not old, 'transforms that this script does not know'
    systems = [dict(name=OWN, axes=axes)]; more = {}
    for d in sets:
        t = d['coordinateTransformations']; ends = dict(input=dict(path=d['path']), output=dict(name=OWN)); assert [q['type'] for q in t] in (['scale'], ['scale', 'translation'])
        d['coordinateTransformations'] = [dict(type='scale', scale=t[0]['scale'], **ends) if len(t) == 1 else dict(type='sequence', transformations=t, **ends)]
    if link:
        system, a = link; systems.append(dict(name=system, axes=copy.deepcopy(axes))); ends = dict(input=dict(name=OWN), output=dict(name=system))
        if a and len(axes) == 2: assert a[0] == [1, 0, 0, 0] and not a[1][0] and not a[2][0]; a = [r[1:] for r in a[1:]]
        more = dict(coordinateTransformations=[dict(type='affine', affine=a, **ends) if a else dict(type='identity', **ends)])
    return dict(name=name, coordinateSystems=systems, datasets=sets, **more, **m, metadata=dict(description=levels))


def group(doc, link):
    doc = copy.deepcopy(doc); o = doc['attributes']['ome']; assert o['version'] == '0.5'; o['version'] = '0.6'
    levels = doc['attributes'].get('conversion', {}).get('levels', 'every second row and column of the level before')      # region maps have no "conversion"
    if 'multiscales' in o: o['multiscales'] = [multiscale(m, link, levels) for m in o['multiscales']]
    if 'image-label' in o: o['image-label'].pop('version', None)                  # 0.6 has one version for the whole store
    return doc


def new_file(p, text):
    """a new file under this name, never written into the linked one"""
    t = p + '.new'
    with open(t, 'w') as f: f.write(text)
    os.replace(t, p)


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('out'); A.add_argument('--text'); A.add_argument('--only', default=''); a = A.parse_args(); S, O = os.path.abspath(a.study), os.path.abspath(a.out)
    if os.path.exists(O): sys.exit(f'{a.out} exists. Remove it first.')
    L = links(S); n = dict(linked=0, zarr=0, text=0)
    for d, dirs, files in os.walk(S):
        rel = os.path.relpath(d, S); z = rel[:rel.index('.ome.zarr') + 9] if '.ome.zarr' in rel else None
        dirs[:] = sorted(q for q in dirs if not q.endswith('.ome.zarr') or re.search(a.only, os.path.join(rel, q))); os.makedirs(os.path.join(O, rel), exist_ok=True)
        for f in files:
            if rel == '.' and f == 'dandiset.yaml': continue              # upload.py writes it
            p, q = os.path.join(d, f), os.path.join(O, rel, f)
            if z and f == 'zarr.json' and (doc := json.load(open(p)))['node_type'] == 'group': new_file(q, json.dumps(group(doc, L.get(image_of(z))), indent=2) + '\n'); n['zarr'] += 1
            else: os.link(p, q); n['linked'] += 1
    for d, _, files in os.walk(a.text) if a.text else []:
        for f in files: q = os.path.join(O, os.path.relpath(os.path.join(d, f), a.text)); assert os.path.exists(q), q; new_file(q, open(os.path.join(d, f)).read()); n['text'] += 1
    print(f"{n['linked'] - n['text']} files linked, {n['zarr']} zarr.json and {n['text']} texts written; {sum(v[1] is not None for v in L.values())} bright-field images have a transform")
