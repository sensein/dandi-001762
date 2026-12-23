"""Builds the BIDS study for the slides of MR243 from the tables and the finished OME-Zarr stores. Changes no image, uploads nothing.

  make_bids.py OUT                 needs all 253 stores; stores are hard-linked, so never edit them in place
  make_bids.py OUT --partial       only the stores that are finished
  make_bids.py OUT --stubs         all names with empty stores, only to check names and tables
  make_bids.py --names TSV         only the table of old and new names
  --tables DIR                     folder with manifest.tsv and images.tsv of convert/tables.py (default: info/)
  --part bfdf=DIR --part atlas=DIR derivative datasets to add under derivatives/ (rules in README.md)

The environment variable STACK_DIR names the folder with info/ (tables), omezarr/ (stores) and atlas/.
"""
import argparse, collections, csv, datetime, json, os, re, shutil
ROOT = os.path.abspath(os.environ['STACK_DIR'])
BIDS = '1.11.2'; SUB = 'sub-MR243'; DATE = '2026-12-23'; VERSION = '0.2.1'; REPO = 'https://github.com/sensein/dandi-001762'; TABLES = ROOT + '/info'
AUTHORS = ['Marina Rita Celestine', 'Satrajit Ghosh', 'Kabilar Gunalan', 'Suzanne Haber', 'Julia Lehman', 'Chiara Maffei']      # by last name
CHANGES = f'''{VERSION} {DATE}
  - All pixels of one level of an image are now in one file (before: one file for each 8192 x 8192 pixels). The compressed pixels did not change.
0.2.0 2026-12-23
  - The metadata of all OME-Zarr files are now version 0.6 (before: 0.5). The pixels did not change.
  - 100 bright-field images, and their region maps, now hold the transform to the dark-field image of the same tissue. Viewers that use it open them in the position of the dark-field image.
0.1.0 2026-12-22
  - First version.'''
# First line of the study README, rawbids/README.md and the DANDI description (project lead, 22 December 2026).
# For a published version set it to '': it then disappears from all three.
NOTICE = '**WORK IN PROGRESS.** Files, names and region maps may still change.'
FUNDERS = [dict(name='National Institute of Mental Health', ror='https://ror.org/04xeg9z08', award='P50MH106435'),
           dict(name='National Institute of Mental Health', ror='https://ror.org/04xeg9z08', award='R24MH117295'),
           dict(name='National Institute of Neurological Disorders and Stroke', ror='https://ror.org/01s5ya894', award='UM1NS132358')]
FUNDING = [f"{x['name']}, {x['award']}" for x in FUNDERS]
UM_BF, UM_DF = 0.438748, 0.439701
rd = lambda p: list(csv.DictReader(open(p), delimiter='\t'))

STAIN = {'Nissl': 'nissl', 'FS': 'FS'}
TEXT = {'Nissl': 'Nissl stain; the dye is not known.',
        'FS': 'Tracer Fluorescein Dextran (FS in the file names of the laboratory). How the tracer was made visible is not known.'}
SHOWS = {('DF', 73, 'a'): 'Shows the pieces a, e, i and o of the bright-field images (chunks 01, 05, 09 and 15), matched by registration.',
         ('DF', 73, 'b'): 'Shows the other 14 pieces of the bright-field images, matched by registration.'}

def plan():
    """One record per .jp2 file."""
    sha = {r['path']: r['sha256'] for r in rd(TABLES + '/manifest.tsv')}; P = []
    for r in rd(TABLES + '/images.tsv'):
        old = r['path']; base = os.path.basename(old)[:-4]; mode = 'DF' if base.endswith('DF') else 'BF'
        kind = 'Nissl' if 'Nissl' in base else 'FS'; comp, num, let = re.search(r'_c(\d+)_s(\d+)([a-z])', base).groups(); n = int(num)
        remarks = []; chunk = run = None; section = n
        if let != 'n' or (kind, mode, n) == ('FS', 'BF', 73):
            chunk = ord(let) - 96
        if (kind, mode, n) == ('FS', 'DF', 74): chunk = None; remarks.append('Shows all 11 pieces of the slide in one image, so it has no chunk number.')
        if (kind, mode, n, let) == ('FS', 'BF', 73, 'n'): remarks.append('Here n is the 14th of the pieces a to r, not the usual ending n.')
        if (kind, mode) == ('FS', 'BF') and n in (23, 24):
            section, run = 24, 1 if n == 23 else 2
            remarks.append('One of two scans of section 24. ' + ('The old name says section 23, but the image shows the same tissue as the scan with the old number 24.' if n == 23 else 'The other one has the old number 23.'))
        if (kind, mode, n) == ('FS', 'DF', 16): remarks.append('Stitching fault in the scan: the block above about row 11905 and right of about column 49100 (full-resolution pixels) is 116 pixels (51 um) too low against the rest of the image. A strip of tissue about 116 pixels high is missing at the seam.')
        if (kind, mode, n) == ('FS', 'DF', 23): remarks.append('We have no bright-field image of this section.')
        if (kind, mode, n) == ('FS', 'BF', 29): remarks.append('We have no dark-field image of this section.')
        if (kind, mode, n) == ('FS', 'BF', 13): remarks.append('The scan lists 3 scenes; we have 2 images.')
        if (kind, n) == ('Nissl', 75): remarks.append('Parts of other pieces show at the edge; more pieces may exist than the 2 we have.')
        if kind == 'Nissl' and r['scenes_in_scan'] == '2' and let == 'n': remarks.append('The scan lists 2 scenes; we have 1 image.')
        if (mode, n, let) in SHOWS: remarks.append(SHOWS[mode, n, let])
        known = bool(r['pixel_um']); um = UM_DF if mode == 'DF' else UM_BF
        if known: assert abs(float(r['pixel_um']) - um) < 1e-9, old
        else: remarks.append('Lossless .jp2 without metadata; pixel size assumed.')
        sample = f'c{comp}s{section:02d}'
        name = f'{SUB}_sample-{sample}_stain-{STAIN[kind]}' + (f'_run-{run}' if run else '') + (f'_chunk-{chunk:02d}' if chunk else '') + f'_{mode}'
        P.append(dict(old=old, name=name, sample=sample, comp=comp, kind=kind, mode=mode, num=n, section=section, letter=let, chunk=chunk, run=run, um=um, known=known,
                      w=int(r['width_px']), h=int(r['height_px']), czi=r['source_czi'], scanned=r['scanned_utc'], sha=sha[old], remarks=remarks, facts=r, distance=0.3 if not known else 0.35 if mode == 'DF' else 0.55))
    assert len({p['name'] for p in P}) == len(P) == 253
    return P

def sidecar(p):
    d = collections.OrderedDict(PixelSize=[p['um']] * 2, PixelSizeUnits='um'); f = p['facts']; wt = f['wavelet'].startswith('5-3')
    d['PixelSizeSource'] = ('Metadata of the .jp2 file.' if p['known'] else
        'ASSUMED. The .jp2 file has no metadata. The value is that of all bright-field files with metadata.'
        + (' The alignment with the dark-field image agrees with it to 0.1 %.' if p['kind'] == 'FS' else ' It could not be checked.'))
    if f['scanner']:
        d.update(Manufacturer='Zeiss', ManufacturersModelName=f['scanner'], SoftwareVersions=f['software'], Magnification=float(f['magnification']), NumericalAperture=float(f['numerical_aperture']), Immersion=f['immersion'],
                 OtherAcquisitionParameters=f"Objective {f['objective']}; camera {f['camera']}; bright field.")
    else:
        d['OtherAcquisitionParameters'] = 'Scanner, objective and camera are not known: the .jp2 file does not name them.'
    d.update(BodyPart='BRAIN', SampleEnvironment='ex vivo', SampleStaining=TEXT[p['kind']])
    d['SectionNumber'] = p['section']; d['SectionNumberNote'] = 'Number from the file name' + (' (corrected, see Remarks)' if p['num'] != p['section'] else '') + '. It is not the position in the brain; see derivatives/stack/stack.tsv.'
    if p['chunk']: d['PieceLetter'] = p['letter']
    first = f"Zeiss CZI from the scanner: JPEG XR with loss, quality {f['scan_quality']}." if f['scan_compression'] else 'The scan itself: format and compression are not known.'
    second = 'JPEG 2000 ' + ('without loss' if wt else 'with loss') + f", {float(f['measured_ratio']):.0f}:1 against the raw size; this is the .jp2 file named in SourceFile."
    d['CompressionHistory'] = [first, second, f"JPEG XL with loss, distance {p['distance']}, in this OME-Zarr file."]
    d['SourceFile'] = p['old']; d['SourceFileSHA256'] = p['sha']
    if p['czi']: d['SourceScan'] = p['czi']
    if p['remarks']: d['Remarks'] = ' '.join(p['remarks'])
    return d

def table(path, rows, desc=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(rows[0].keys()); [w.writerow(['n/a' if v in ('', None) else v for v in r.values()]) for r in rows]
    if desc: assert set(desc) == set(rows[0]), set(desc) ^ set(rows[0]); js(path[:-4] + '.json', desc)
def js(path, d): os.makedirs(os.path.dirname(path), exist_ok=True); open(path, 'w').write(json.dumps(d, indent=2, ensure_ascii=False) + '\n')
def txt(path, s): os.makedirs(os.path.dirname(path), exist_ok=True); open(path, 'w').write(s.strip('\n') + '\n')
D = lambda s, **k: dict(Description=s, **k)

def stack(P):
    """Order and position from the table of the atlas work (one line per slide and piece of tissue)."""
    f = ROOT + '/atlas/out/bids/stack.tsv'; pos = collections.defaultdict(list)
    for r in rd(f) if os.path.exists(f) else []: pos[r['slide']].append((float(r['depth_mm']), float(r['depth_sd_mm'])))
    rows = []
    for p in P:
        q = pos.get(p['old']); y = round(sum(a for a, _ in q) / len(q), 2) if q else None; sd = round(max(b for _, b in q), 2) if q else None
        rows.append(dict(filename=f"{SUB}/micr/{p['name']}.ome.zarr", sample_id='sample-' + p['sample'], section=p['section'], stain=STAIN[p['kind']], contrast=p['mode'], chunk=p['chunk'], run=p['run'],
                         order=None, position_mm=y, position_sd_mm=sd, position_source='automatic registration to a template, not checked by a person' if q else 'not known'))
    known = sorted({(r['position_mm'], r['sample_id']) for r in rows if r['position_mm'] is not None})
    first = {}; [first.setdefault(s, a) for a, s in known]; rank = {s: i + 1 for i, s in enumerate(sorted(first, key=lambda s: (first[s], s)))}
    for r in rows: r['order'] = rank.get(r['sample_id'])
    return sorted(rows, key=lambda r: (r['order'] or 10**6, r['filename']))

STACK_DESC = dict(
    filename=D('Image, relative to the folder rawbids.'), sample_id=D('Physical section, as in samples.tsv.'), section=D('Section number from the old file name (23 corrected to 24 for run-1 of c19s24). It is not the position.'),
    stain=D('Stain, as in the file name.', Levels=dict(nissl='Nissl', FS='Tracer Fluorescein Dextran')), contrast=D('Kind of image.', Levels=dict(BF='bright field', DF='dark field')),
    chunk=D('Number of the piece, if the image shows only a part of the section.'), run=D('Number of the scan, if the same section was scanned twice.'),
    order=D('Best known order along the cutting direction, 1 = most anterior. Both images of one section have the same number.'),
    position_mm=D('Best known position along the cutting direction, in the space of the template, larger = more posterior. It is not a distance measured in this brain.', Units='mm'), position_sd_mm=D('Estimated uncertainty of the position (standard deviation).', Units='mm'),
    position_source=D('How the position is known.'))

READ = '''
import asyncio, imagecodecs, zarr
from zarr.abc.codec import ArrayBytesCodec
from zarr.registry import register_codec

class JpegXL(ArrayBytesCodec):
    is_fixed_size = False
    def __init__(self, configuration=None): self.configuration = configuration or {}
    @classmethod
    def from_dict(cls, data): return cls(data.get("configuration"))
    def to_dict(self): return {"name": "jpegxl", "configuration": self.configuration}
    def compute_encoded_size(self, n, spec): raise NotImplementedError
    async def _decode_single(self, data, spec):
        a = await asyncio.to_thread(imagecodecs.jpegxl_decode, data.as_numpy_array())
        return spec.prototype.nd_buffer.from_numpy_array(a.reshape(spec.shape))

register_codec("jpegxl", JpegXL)

slide = zarr.open_group("rawbids/sub-MR243/micr/sub-MR243_sample-c19s12_stain-FS_BF.ome.zarr", mode="r")
small = slide["5"][:]                               # whole slide, 32 times smaller: color, y, x
detail = slide["0"][:, 20000:21000, 30000:31000]    # full resolution, only this window is read
'''

def readme(P):
    n = collections.Counter((p['kind'], p['mode']) for p in P)
    return f'''
# Macaque MR243: Nissl and tracer sections

Microscope images of brain sections of one rhesus macaque (*Macaca mulatta*), MR243. Each image is one OME-Zarr file.

| Images | Stain | Mode | Number |
|---|---|---|---|
| `*_stain-nissl_*BF` | Nissl | bright field | {n['Nissl', 'BF']} |
| `*_stain-FS_*BF` | tracer Fluorescein Dextran | bright field | {n['FS', 'BF']} |
| `*_stain-FS_*DF` | tracer Fluorescein Dextran | dark field | {n['FS', 'DF']} |

## Names

Example: `sub-MR243_sample-c19s13_stain-FS_chunk-02_BF.ome.zarr`

- `sample` is the physical section: series (`c09` Nissl, `c19` tracer) and section number from the old file name. **c09s13 and c19s13 are different sections.**
- Bright field (BF) and dark field (DF) with the same sample show the same section. They are separate images and do not lie on top of each other as stored.
- `chunk` is a piece of a section, a = 01, b = 02 and so on. Bright and dark field count their pieces separately.
- `run` is a second scan. Only c19s24 has two; one of them had the old number 23. So c19s23 has no bright field here, and c19s29 has no dark field.
- **The section number is not the position in the brain.** The best known order is in `derivatives/stack/stack.tsv` of the study.
- The old file name is in `sub-MR243/sub-MR243_scans.tsv` and in `SourceFile` in the JSON file beside each image.

## Before you measure

- **The images were compressed with loss more than once.** Bright field: JPEG XR at quality 85 in the CZI file of the scanner, then JPEG 2000 at 17:1 to 20:1, then JPEG XL here. Dark field: JPEG 2000 at 20:1 to 80:1, then JPEG XL here; what came before is not known. The 7 bright-field images named below are an exception: JPEG 2000 without loss, and what came before is not known. `CompressionHistory` in each JSON file has the steps.
- **The pixel size is assumed for 7 bright-field images**: chunks 01, 05, 06, 09 and 15 of c19s73 and both chunks of c09s75. Their JPEG 2000 files had no metadata. For the 5 pieces of c19s73, the alignment with dark field agrees with the value to 0.1 %; the 2 pieces of c09s75 could not be checked. All other pixel sizes come from the files: 0.438748 µm in bright field, 0.439701 µm in dark field.
- **Left and right are not confirmed.** The images are stored as they came, not turned or mirrored.
- **The dark-field image of c19s16 has a stitching fault.** The block at the top right is 116 pixels (51 µm) too low against the rest. `Remarks` in its JSON file gives the place.
- Dark-field images look almost black until you brighten them.
- Around the tissue, bright-field images are plain white beyond an edge with steps.
- On c19s73 and c19s74 lie loose pieces of tissue. It is not known whether they come from one section.

## To be added or confirmed

Age, sex and weight of the animal; left and right; fixation; section thickness; the dye of the Nissl stain; the place of the tracer injection; how the tracer was made visible; scanner and optics of the dark-field images. These details will be added to the metadata.

## How to read the images

The pixels are compressed with JPEG XL inside Zarr version 3. This codec is proposed for Zarr but was not in its list of registered codecs in December 2026, so the public Neuroglancer, for example, can't show the files yet. To download one image, use the DANDI client (`pip install dandi`):

```bash
dandi download --preserve-tree dandi://dandi/001762/rawbids/sub-MR243/micr/sub-MR243_sample-c19s12_stain-FS_BF.ome.zarr
cd 001762
```

Then, in the folder that holds `rawbids`, with Python 3.12 or later and `pip install zarr imagecodecs`:

```python{READ}```

The files are OME-Zarr 0.6. Level 0 is full resolution, and each next level is half as large. Each level is one file of compressed parts of 512 x 512 pixels, with an index at its start. A program reads the index and then only the parts that it needs. The largest file has 1.8 GB. The axes are color (red, green, blue), y and x. Tested with zarr 3.4.2 and imagecodecs 2026.11.11.

## Coordinate systems and transforms

**100 bright-field images open in the position of their dark-field image**, if the viewer uses the transform in the metadata. The two images then lie on top of each other. The code of Neuroglancer of December 2026 does this, but the public Neuroglancer can't read the pixels yet.

These programs ignore the transform without a message, so there the two images do not lie on top of each other: napari with napari-ome-zarr 0.11.0, and `Reader` of ome-zarr 0.21.0 for Python. The Python packages ome-zarr-models 1.9.1 and ome-zarr 0.21.0 (`OMEZarrMultiscale`) give you the transform, but do not apply it. With zarr alone, as in the example above, you get the stored pixels.

In the `zarr.json` of each image:

- `physical`, in every image: pixel number times pixel size, in micrometers. The center of the first pixel is (0, 0).
- A second system in these 100 bright-field images has the name of the dark-field image, for example `sub-MR243_sample-c19s01_stain-FS_DF`. An affine transform goes from `physical` to it.
- The dark-field image has a system with the same name. There it is equal to `physical`.

The transforms were computed from the images, and no person checked them. **Read `derivatives/bfdf/README.md` of the study before you use them at full zoom.** It gives the error of each pair and separate transforms for the two halves of the tissue. In c19s16 the transform does not hold at the scan fault. c19s53 has a transform for its left half only, so its image holds none. c19s29 has no dark-field image.

The sections are not aligned with each other. `derivatives/stack/` gives only their order and position.

## How the files were made

Each image was converted from one JPEG 2000 file. The scripts are at {REPO}, version {VERSION}.
'''

PART = dict(
    bfdf='''- `derivatives/bfdf/`: transforms that bring bright field and dark field of the same section into register. They were computed from the images. The images hold the main transform too.''',
    atlas='''- `derivatives/atlas/`: maps of a few brain regions, for most of the sections. **Nobody drew these regions on the sections.** They come from public atlases, placed by automatic registration, and no person checked them. Its README names the atlases and their licenses.''')

def study(parts):
    return '''
# Haber Lab Connectome: public data

Present content: Nissl and tracer sections of one rhesus macaque, MR243.

- `rawbids/`: the images. **Start with its README**: names, limits of the data, and how to open the files.
- `derivatives/stack/`: a table with the best known order and position of the sections.
''' + ''.join(PART[k] + '\n' for k in PART if k in parts) + f'''
The scripts are at {REPO}, version {VERSION}.
'''

STACKMD = '''
# Order and position of the sections

`stack.tsv` has one line per image: section, stain, order and position along the cutting direction. `stack.json` explains the columns.

- The positions come from an automatic registration of the sections to a macaque template. **No person checked them.**
- They are places in the template, not distances measured in this brain.
- Sections without a position have n/a and stand last.
'''

def noticed(text):
    """the notice right under the title"""
    title, rest = text.strip('\n').split('\n', 1); return title + '\n' + (f'\n{NOTICE}\n' if NOTICE else '') + rest

def check_part(name, src, P):
    # every image a derivative names must exist in rawbids
    known = {(p['sample'], STAIN[p['kind']], p['run'], p['chunk'], p['mode']) for p in P}; bad = []
    for d, _, F in os.walk(src):
        if '.zarr' in d: continue
        for f in F + [x for x in _ if x.endswith('.zarr')]:
            if not f.lower().startswith('sub-'): continue
            g = lambda k: (re.search(rf'_{k}-([A-Za-z0-9]+)', f) or [None, None])[1]; num = lambda v: int(v) if v else None
            if g('sample') is None: continue
            modes = [g('acq')] if g('acq') else ['BF', 'DF']
            if not f.startswith(SUB + '_') or not any((g('sample'), g('stain'), num(g('run')), num(g('chunk')), m) in known for m in modes): bad.append(f)
    dd = json.load(open(src + '/dataset_description.json')); miss = [k for k in ('Name', 'BIDSVersion', 'DatasetType', 'License', 'GeneratedBy', 'SourceDatasets') if k not in dd] + [f for f in ('README.md',) if not os.path.exists(f'{src}/{f}')]
    if bad or miss: raise SystemExit(f'{name}: missing {miss}; {len(bad)} names without an image in rawbids, such as {bad[:3]}')

def finished(P, partial):
    S = {}
    for p in P:
        series, base = p['old'].split('/')[0], os.path.basename(p['old'])[:-4]; d, c = f'{ROOT}/omezarr/{series}/{base}.ome.zarr', f'{ROOT}/omezarr/checks/{base}.json'
        if os.path.exists(d) and os.path.exists(c): S[p['old']] = (d, json.load(open(c)))
    if len(S) < len(P) and not partial: raise SystemExit(f'{len(S)} of {len(P)} stores are finished')
    return S

def build(out, P, stores=None, parts=None):
    raw = out + '/rawbids'; micr = f'{raw}/{SUB}/micr'; parts = parts or {}
    if os.path.exists(out): raise SystemExit(out + ' exists')
    for k, src in parts.items(): check_part(k, src, P)
    os.makedirs(micr)
    if stores is not None: P = [p for p in P if p['old'] in stores]
    for p in P:
        dst = f"{micr}/{p['name']}.ome.zarr"
        if stores is None: js(dst + '/zarr.json', dict(zarr_format=3, node_type='group', attributes={}))      # a stub: valid Zarr, no image
        else:
            src, chk = stores[p['old']]; shutil.copytree(src, dst, copy_function=os.link)
            g = json.load(open(src + '/zarr.json')); A = g['attributes']; m = A['ome']['multiscales'][0]; s = m['datasets'][0]['coordinateTransformations'][0]['scale']; a = json.load(open(src + '/0/zarr.json'))
            codec = a['codecs'][0]['configuration']['codecs'][1]
            assert s[1] == s[2] == p['um'] and A['pixel_size_assumed'] == (not p['known']), (p['old'], s)
            assert a['shape'] == [3, p['h'], p['w']] and codec['name'] == 'jpegxl' and codec['configuration']['distance'] == p['distance'], (p['old'], a['shape'], codec)
            assert A['conversion']['source']['sha256'] == p['sha'] and sum(len(F) for _, _, F in os.walk(src)) == chk['files'], p['old']
            m['name'] = p['name']; os.remove(dst + '/zarr.json'); js(dst + '/zarr.json', g)                    # a new file: the source store stays as it is
        js(f"{micr}/{p['name']}.json", sidecar(p))
    lic = dict(License='CC-BY-4.0', Authors=AUTHORS, Funding=FUNDING); by = lambda name, what: [dict(Name=name, Version=VERSION, Description=what, CodeURL=REPO)]
    js(raw + '/dataset_description.json', dict(Name='Macaque MR243: Nissl and tracer sections', BIDSVersion=BIDS, DatasetType='raw', GeneratedBy=by('dandi-001762', 'Each JPEG 2000 file became one OME-Zarr 0.6 file with JPEG XL. Nothing was cropped, turned or recolored.'), **lic))
    txt(raw + '/README.md', noticed(readme(P))); txt(raw + '/CHANGES', CHANGES)
    table(raw + '/participants.tsv', [dict(participant_id=SUB, species='Macaca mulatta', strain=None, sex=None, age=None, weight=None)],
          dict(participant_id=D('Animal.'), species=D('Species, name from the NCBI Taxonomy.'), strain=D('Strain; not known.'), sex=D('Sex; not known.', Levels=dict(M='male', F='female')), age=D('Age; not known.', Units='year'), weight=D('Weight; not known.', Units='kg')))
    S = collections.OrderedDict()
    for p in P: S.setdefault(p['sample'], []).append(p)
    table(raw + '/samples.tsv', [dict(sample_id='sample-' + k, participant_id=SUB, sample_type='tissue', pathology=None, derived_from=None, series='c' + v[0]['comp'], section=v[0]['section'], stain=STAIN[v[0]['kind']],
                                      bright_field_images=sum(p['mode'] == 'BF' for p in v), dark_field_images=sum(p['mode'] == 'DF' for p in v)) for k, v in sorted(S.items())],
          dict(sample_id=D('Physical section.'), participant_id=D('Animal.'), sample_type=D('Kind of sample.'), pathology=D('Pathology; not known.'), derived_from=D('Sample from which this one was taken; not used.'),
               series=D('Series code from the old file name.', Levels=dict(c09='Nissl series', c19='tracer series')), section=D('Section number from the old file name. It is not the position in the brain.'),
               stain=D('Stain, as in the file name.', Levels=dict(nissl='Nissl', FS='Tracer Fluorescein Dextran')), bright_field_images=D('Number of bright-field images.'), dark_field_images=D('Number of dark-field images.')))
    iso = lambda s: re.sub(r'(\.\d{1,6})\d*Z$', r'\1Z', s) if s else None
    table(f'{raw}/{SUB}/{SUB}_scans.tsv', [dict(filename=f"micr/{p['name']}.ome.zarr", acq_time=iso(p['scanned']), source_file=p['old']) for p in sorted(P, key=lambda p: p['name'])],
          dict(filename=D('Image.'), acq_time=D('Time of the scan (UTC), from the metadata of the file; n/a if the file has none.'), source_file=D('File from which the image was made, with its old name.')))
    js(out + '/dataset_description.json', dict(Name='Haber Lab Connectome - Public data', BIDSVersion=BIDS, DatasetType='study', **lic))
    txt(out + '/README.md', noticed(study(parts))); txt(out + '/CHANGES', CHANGES); txt(out + '/.bidsignore', 'dandiset.yaml')
    d = out + '/derivatives/stack'
    js(d + '/dataset_description.json', dict(Name='Order and position of the sections', BIDSVersion=BIDS, DatasetType='derivative', GeneratedBy=by('stack', 'Table made from an automatic registration of the sections to a macaque template.'), SourceDatasets=[dict(URL='../../rawbids/')], **lic))
    txt(d + '/README.md', STACKMD); txt(d + '/.bidsignore', 'stack.tsv\nstack.json'); table(d + '/stack.tsv', stack(P), STACK_DESC)
    for k, src in parts.items():
        dst = f'{out}/derivatives/{k}'; shutil.copytree(src, dst, copy_function=os.link); f = dst + '/dataset_description.json'; dd = json.load(open(f)); dd['Authors'] = AUTHORS; dd['Funding'] = FUNDING; os.remove(f); js(f, dd)

def decisions(path, P):
    R = []
    def add(sel, q, rec): R.extend(dict(old_name=p['old'], new_name=p['name'], question=q, recommendation=rec) for p in P if sel(p))
    add(lambda p: p['run'], 'Two scans of the same section 24, one of them named 23. Keep both?', 'Keep both, as run-1 (old number 23, scanned first) and run-2.')
    add(lambda p: not p['known'], 'No pixel size in the file. Use the value of the other scans?', 'Yes, marked as assumed. BIDS requires a pixel size, so the alternative is to leave the file out.')
    add(lambda p: p['kind'] == 'FS' and p['section'] in (73, 74) and p['known'], 'Loose pieces on one slide. From one section or from several?', 'Upload as pieces (chunk) of one sample; ask the laboratory before the first published version.')
    table(path, R)

def names(path, P):
    table(path, [dict(old_name=p['old'], new_path=f"rawbids/{SUB}/micr/{p['name']}.ome.zarr", sample='sample-' + p['sample'], stain=STAIN[p['kind']], mode=p['mode'], piece=p['letter'] if p['chunk'] else None, chunk=p['chunk'], run=p['run'],
                      pixel_um=p['um'], pixel_size_known='yes' if p['known'] else 'no, assumed', remarks=' '.join(p['remarks'])) for p in P])

if __name__ == '__main__':
    os.umask(0o077); A = argparse.ArgumentParser(); A.add_argument('out', nargs='?'); A.add_argument('--partial', action='store_true'); A.add_argument('--stubs', action='store_true')
    A.add_argument('--part', action='append', default=[], metavar='NAME=DIR'); A.add_argument('--tables'); A.add_argument('--names'); A.add_argument('--decisions'); a = A.parse_args(); TABLES = a.tables or TABLES; P = plan()
    parts = dict(x.split('=', 1) for x in a.part); assert set(parts) <= set(PART), 'known parts: ' + ', '.join(PART)
    if a.names: names(os.path.abspath(a.names), P)
    if a.decisions: decisions(os.path.abspath(a.decisions), P)
    if a.out: build(os.path.abspath(a.out), P, None if a.stubs else finished(P, a.partial), {k: os.path.abspath(v) for k, v in parts.items()})
