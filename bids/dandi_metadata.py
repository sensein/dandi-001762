"""Metadata of the DANDI page of 001762: builds the proposal from a finished study and shows what differs from the page.

    dandi_metadata.py STUDY OUTDIR            writes the proposal, the text and the table of differences; sends nothing
    dandi_metadata.py STUDY OUTDIR --checks CHECKS --apply    then sends it, but only if DANDI holds the whole study (see remote.py)
    dandi_metadata.py --people-only OUTDIR [--apply]    before the upload, without a study: only authors and funders, and the notice in front of the present description

Environment variables, set by the person who runs it:
    CONTACT_EMAIL    address of the contact person; without it the proposal has a placeholder and --apply stops
    DANDI_API_KEY    token, only for --apply

Only name, description, contributor, about, keywords and relatedResource are changed. Without --people-only, --apply needs a complete study (253 images, all parts).
"""
import argparse, collections, copy, glob, json, os, re, sys, urllib.error, urllib.request
import remote
from make_bids import AUTHORS, FUNDERS, NOTICE, PART, REPO, SUB

API = 'https://api.dandiarchive.org/api'; PAGE = '/dandisets/001762/versions/draft/'; CONTACT = 'Satrajit Ghosh'; NOBODY = 'contact@example.org'
UPLOADING = 'Upload in progress; not all files are here yet.'       # only with --people-only; the full text replaces it
FIELDS = ('name', 'description', 'contributor', 'about', 'keywords', 'relatedResource')
ORCID = {'Satrajit Ghosh': '0000-0002-5312-6729', 'Kabilar Gunalan': '0000-0001-6964-4865', 'Chiara Maffei': '0000-0002-3837-0635'}      # those already used on DANDI
ALLINEATE = 'https://sensein.group/allineate/'
# Set to True only after a slide of this dataset was opened on that public page (see README.md). It changes one sentence of the description and the name of the resource.
ALLINEATE_OPENS = False
if ALLINEATE_OPENS: ALLINEATE += '?data=001762'      # lists the images of this dandiset; ?data=001762/<path> opens one
OBO = 'http://purl.obolibrary.org/obo/'


def call(api, method='GET', body=None, token=None):
    h = {'Accept': 'application/json'} | ({'Content-Type': 'application/json', 'Authorization': 'token ' + token} if token else {})
    return json.load(urllib.request.urlopen(urllib.request.Request(api + PAGE, method=method, data=json.dumps(body).encode() if body else None, headers=h), timeout=120))


def is_public(url):
    try: return urllib.request.urlopen(url, timeout=60).status == 200
    except urllib.error.URLError: return False


def facts(study):
    """numbers and parts, counted in the study folder"""
    stores = glob.glob(f'{study}/rawbids/{SUB}/micr/*.ome.zarr'); names = [os.path.basename(p) for p in stores]; n = collections.Counter(re.search(r'stain-(\w+?)_.*?(BF|DF)\.ome\.zarr$', x).groups() for x in names)
    size = {round(json.load(open(p[:-9] + '.json'))['PixelSize'][0], 2) for p in stores}; assert size == {0.44}, size
    atlas = {re.search(r'_seg-([A-Za-z0-9]+)_', os.path.basename(p))[1] for p in glob.glob(f'{study}/derivatives/atlas/{SUB}/micr/*_seg-*_dseg.ome.zarr')}
    return dict(images=len(names), nissl=n['nissl', 'BF'], bf=n['FS', 'BF'], df=n['FS', 'DF'], samples=len({re.search(r'_sample-([A-Za-z0-9]+)_', x)[1] for x in names}), parts=sorted(k for k in PART if os.path.isdir(f'{study}/derivatives/{k}')), atlas=sorted(atlas))


def description(f):
    also = ['the order of the sections along the brain'] + ['transforms from bright field to dark field'] * ('bfdf' in f['parts'])
    names = [v for k, v in (('CHARMSARM', 'CHARM, SARM'), ('HOMBA', 'HOMBA')) if k in f['atlas']]
    if names: also.append(f"maps of a few brain regions, such as caudate nucleus, putamen and thalamus, from public atlases ({', '.join(names)})")
    also = also[0] if len(also) == 1 else ' and '.join(also) if len(also) == 2 else ', '.join(also[:-1]) + ', and ' + also[-1]
    opens = f'They open in the browser in [allineate]({ALLINEATE}).' if ALLINEATE_OPENS else "Neuroglancer, for example, can't open them yet."
    return '\n\n'.join([NOTICE] * bool(NOTICE) + [
        f"Microscope images of brain sections of one rhesus macaque (*Macaca mulatta*), MR243: {f['nissl']} bright-field images of Nissl-stained sections, and {f['bf']} bright-field and {f['df']} dark-field images of sections with the tracer Fluorescein Dextran. The pixel size is 0.44 µm.",
        f"The {f['images']} images are OME-Zarr 0.6 files in a BIDS study. They are compressed with JPEG XL, with some loss. {opens}",
        f"Also included: {also}. " + ('Order and maps come from automatic registration; no person checked them.' if names else 'The order comes from automatic registration and was not checked by a person.'),
        "Additional details, for example on the animal and the sections, will be added to the metadata.",
        "Start with `rawbids/README.md`. It explains the file names, the limits of the data, and how to open the files."])


def proposal(now, f, email, repo_public):
    """f = None: people and funders only"""
    new = copy.deepcopy(now); C = []
    for n in AUTHORS:
        first, last = n.rsplit(' ', 1); c = dict(schemaKey='Person', name=f'{last}, {first}', roleName=['dcite:Author'], includeInCitation=True)
        if n in ORCID: c['identifier'] = ORCID[n]
        if n == CONTACT: c['roleName'].append('dcite:ContactPerson'); c['email'] = email
        C.append(c)
    new['contributor'] = C + [dict(schemaKey='Organization', name=x['name'], identifier=x['ror'], roleName=['dcite:Funder'], awardNumber=x['award'], includeInCitation=False) for x in FUNDERS]
    if f is None:
        old = now.get('description') or ''
        if UPLOADING not in old and not (NOTICE and old.startswith(NOTICE)): new['description'] = f'{NOTICE} {UPLOADING}\n\n{old}'.strip()
        return new
    new['name'] = 'Haber Lab Connectome - Public data'; new['description'] = description(f)
    new['about'] = [dict(schemaKey='Anatomy', name='brain', identifier=OBO + 'UBERON_0000955'), dict(schemaKey='GenericType', name='Macaca mulatta', identifier=OBO + 'NCBITaxon_9544')]
    new['keywords'] = ['rhesus macaque', 'histology', 'brain sections', 'Nissl stain', 'neuronal tracer', 'Fluorescein Dextran', 'bright-field microscopy', 'dark-field microscopy', 'whole-slide imaging', 'OME-Zarr', 'BIDS'] + ['brain atlas'] * bool(f['atlas'])
    r = lambda name, url, rel, kind, where: dict(schemaKey='Resource', name=name, url=url, relation='dcite:' + rel, resourceType='dcite:' + kind, repository=where)
    R = [r('Scripts that made this dataset', REPO, 'IsCompiledBy', 'Software', 'GitHub')] if repo_public else []
    R.append(r('allineate: browser viewer to open, compare and annotate ' + ('these images' if ALLINEATE_OPENS else 'images; support for the files of this dataset is in preparation'), ALLINEATE, 'References', 'Software', 'GitHub: sensein/allineate'))
    if f['atlas']: R.append(r('LINC macaque template', 'https://dandiarchive.org/dandiset/001372', 'References', 'Dataset', 'DANDI'))
    if 'CHARMSARM' in f['atlas']:
        R += [r('NMT v2.0 symmetric macaque template, with the atlases CHARM and SARM', 'https://afni.nimh.nih.gov/NMT', 'References', 'Dataset', 'AFNI'),
              r('A comprehensive macaque fMRI pipeline and hierarchical atlas (NMT v2, CHARM)', 'https://doi.org/10.1016/j.neuroimage.2021.117997', 'Cites', 'JournalArticle', 'NeuroImage'),
              r('The Subcortical Atlas of the Rhesus Macaque (SARM) for neuroimaging', 'https://doi.org/10.1016/j.neuroimage.2021.117996', 'Cites', 'JournalArticle', 'NeuroImage')]
    if 'HOMBA' in f['atlas']:
        R += [r('HMBA Adult Rhesus Macaque Brain Atlas, with HOMBA regions', 'https://alleninstitute.github.io/CCF-MAP/descriptions/rhesus_macaque_ccf.html', 'References', 'Dataset', 'Allen Institute'),
              r('Iterative co-creation of harmonized human and non-human primate cellular and structural ontologies and 3D common coordinate frameworks for the basal ganglia (HOMBA)', 'https://doi.org/10.64898/2026.07.30.741796', 'Cites', 'Preprint', 'bioRxiv')]
    new['relatedResource'] = R
    assert {k for k in set(new) | set(now) if new.get(k) != now.get(k)} <= set(FIELDS); return new


def person(c):
    """one contributor in words; addresses are never written out"""
    t = [', '.join(x[6:] for x in c.get('roleName') or []) or 'no role'] + [c[k] for k in ('awardNumber', 'identifier') if c.get(k)] + ['in the citation' if c.get('includeInCitation') else 'not in the citation'] + ['has an e-mail address'] * bool(c.get('email'))
    return '; '.join(t)


def differences(now, new):
    D = []; key = lambda c: (c['name'], c.get('awardNumber')); a, b = ({key(c): c for c in x['contributor']} for x in (now, new))
    say = lambda v: 'empty' if not v else v.replace('\n\n', ' / ') if isinstance(v, str) else '; '.join(x if isinstance(x, str) else x['name'] + (f" <{x.get('identifier') or x.get('url')}>") for x in v)
    for k in FIELDS:
        if k == 'contributor':
            for q in list(b) + [q for q in a if q not in b]:
                o, n = (person(x[q]) if q in x else 'not listed' for x in (a, b))
                if a.get(q) is None or q not in b or not same(b[q], a[q]) or (a[q].get('email') and not b[q].get('email')): D.append((q[0] + (f' ({q[1]})' if q[1] else ''), o, n if q in b else 'removed'))
        elif now.get(k) != new.get(k) and not same(new.get(k), now.get(k)): D.append((k, say(now.get(k)), say(new[k])))
    return D


def same(want, got):
    """every value we want is there; the server may add empty fields"""
    if isinstance(want, dict): return isinstance(got, dict) and all(same(v, got.get(k)) for k, v in want.items())
    if isinstance(want, list): return isinstance(got, list) and len(want) == len(got) and all(map(same, want, got))
    return want == got


def main():
    A = argparse.ArgumentParser(); A.add_argument('paths', nargs='+', metavar='[STUDY] OUTDIR'); A.add_argument('--people-only', action='store_true'); A.add_argument('--apply', action='store_true'); A.add_argument('--checks', help='folder with the checksum lists of the study'); A.add_argument('--api', default=API, help='another server, for tests'); a = A.parse_args()
    if len(a.paths) != (1 if a.people_only else 2): A.error('give OUTDIR' if a.people_only else 'give STUDY and OUTDIR')
    a.out = a.paths[-1]; os.makedirs(a.out, exist_ok=True); fields = ('description', 'contributor') if a.people_only else FIELDS
    email = os.environ.get('CONTACT_EMAIL', NOBODY); f = None if a.people_only else facts(a.paths[0]); now = call(a.api); public = a.people_only or is_public(REPO); new = proposal(now, f, email, public); D = differences(now, new); words = len(new['description'].split()); assert words <= 160, words
    from dandischema.models import Dandiset; Dandiset(**new)
    show = {k: copy.deepcopy(new[k]) for k in fields}; [c.update(email='<CONTACT_EMAIL>') for c in show['contributor'] if c.get('email')]
    json.dump(show, open(a.out + '/dandiset_metadata_proposed.json', 'w'), indent=2, ensure_ascii=False); open(a.out + '/description.md', 'w').write(new['description'] + '\n')
    open(a.out + '/differences.tsv', 'w').write('field\tpage now\tproposal\n' + ''.join('\t'.join(d) + '\n' for d in D))
    print((f'Study: {f}' if f else 'People and funders only') + f'\nDescription: {words} words\nValid for the DANDI schema (draft)\n'); [print(f'{k}\n  now:      {o}\n  proposal: {n}') for k, o, n in D]
    why = [] if f is None else [f"{f['images']} of 253 images"] * (f['images'] != 253) + [f'part {k} is missing' for k in PART if k not in f['parts']] + ['region maps are missing'] * (f['atlas'] != ['CHARMSARM', 'HOMBA'])
    if not public: print('\nNote: the scripts repository is not public yet, so it is left out of the related resources.')
    if why: print('\nNot final: ' + '; '.join(why))
    if not a.apply: return
    if why: sys.exit('Nothing sent: the study is not complete.')
    if f is not None:
        if not a.checks: sys.exit('Nothing sent: give --checks.')
        s, text = remote.compare(a.paths[0], a.checks, a.api); ok = s == remote.RIGHT; print('\n' + text)
        if not ok: sys.exit('Nothing sent: DANDI does not hold the whole study.')
    if not D: print('\nThe page has these values already.'); return
    if email == NOBODY: sys.exit('Nothing sent: CONTACT_EMAIL is not set.')
    token = os.environ.get('DANDI_API_KEY')
    if not token: sys.exit('Nothing sent: DANDI_API_KEY is not set.')
    if call(a.api) != now: sys.exit('Nothing sent: the page changed in the meantime. Run again.')
    try: call(a.api, 'PUT', dict(name=new['name'], metadata=new), token)
    except urllib.error.HTTPError as e: sys.exit(f'The server refused the change: {e.code} {e.reason}')
    got = call(a.api); bad = [k for k in fields if not same(new[k], got.get(k))]; auto = {'dateModified', 'citation', 'assetsSummary', 'id', 'url', 'manifestLocation'}
    if len([c for c in got['contributor'] if c.get('email')]) != 1: bad.append('contributor (e-mail addresses)')
    other = [k for k in set(now) | set(got) if k not in fields and k not in auto and now.get(k) != got.get(k)]
    if bad or other: sys.exit(f'Sent, but check the page: not as sent: {bad}; changed besides: {other}')
    print('\nSent and checked: the page has the new values, and nothing else changed.')


if __name__ == '__main__': main()
