"""Uploads the finished study to DANDI:001762, step by step. Can be stopped and started again: every step first looks at what is done.

    upload.py STUDY CHECKS            only checks that everything is ready, and shows the plan; sends nothing
    upload.py STUDY CHECKS --go       does all steps
    --until STEP                      stops after this step
    --before OLD                      new version with other shards: replace.py puts them in place of those of OLD, the study uploaded before (step shards)
    --one IMAGE                       with --before: only this OME-Zarr, then stop; nothing else is sent

Steps: ready, people, small, shards (only with --before), first, rest, compare, page (see README.md).
The dandiset is open: every file is public as soon as it is there.

Environment variables, set by the person who runs it:
    CONTACT_EMAIL       address of the contact person
    DANDI_TOKEN_FILE    file that holds the DANDI token and nothing else; it is read when needed and never printed
"""
import argparse, json, os, re, subprocess, sys, time, urllib.error, urllib.request
import remote
from make_bids import REPO, SUB, VERSION

STEPS = ['ready', 'people', 'small', 'shards', 'first', 'rest', 'compare', 'page']; HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = f'rawbids/{SUB}/micr/{SUB}_sample-c19s12_stain-FS_BF.ome.zarr'      # the image of the README example
JOBS = '4:6'                                                                  # items at a time : files of one image at a time


def there(url):
    try: return urllib.request.urlopen(url, timeout=60).status == 200
    except urllib.error.URLError: return False


def secret():
    f = os.environ.get('DANDI_TOKEN_FILE') or sys.exit('DANDI_TOKEN_FILE is not set.')
    t = open(f).read().strip()
    if not t or len(t.split()) != 1: sys.exit('DANDI_TOKEN_FILE must hold one token and nothing else.')
    return dict(os.environ, DANDI_API_KEY=t)


def run(*c, **k):
    print('$', *(os.path.basename(c[0]), *c[1:4]), '...' if len(c) > 4 else '', flush=True); subprocess.run(c, check=True, env=secret(), **k)


def send(study, paths):
    """never with --sync, which would delete what is not in the list"""
    run(os.path.join(os.path.dirname(sys.executable), 'dandi'), 'upload', '-J', JOBS, '--existing', 'refresh', *(os.path.join(study, p) for p in paths))


def small(study): return sorted(p for p in E if not p.endswith('.ome.zarr'))


def ready(a):
    p = REPO.replace('https://github.com/', 'https://api.github.com/repos/'); bad = []
    if not there(REPO): bad.append('the repository is not public')
    elif not there(f'{p}/git/ref/tags/v{VERSION}'): bad.append(f'the tag v{VERSION} does not exist')
    if not os.environ.get('CONTACT_EMAIL'): bad.append('CONTACT_EMAIL is not set')
    if not os.path.isfile(os.environ.get('DANDI_TOKEN_FILE', '')): bad.append('DANDI_TOKEN_FILE is not set or not a file')
    try:
        import zarr; zarr.open_array(f'{a.study}/{FIRST}/5', mode='r')[:]
    except Exception as e: bad.append(f'the codec of convert/codec does not work here: {type(e).__name__}')
    print(f'{len(E)} items, {sum(v[0] for v in E.values()) / 1e9:.1f} GB: {len(small(a.study))} small files, {sum(p.endswith(".ome.zarr") for p in E)} OME-Zarr'); print('Not ready: ' + '; '.join(bad) if bad else 'Ready.'); return not bad


def first_image(a):
    """one image, then the same pixels read back from DANDI"""
    send(a.study, [FIRST]); import numpy as np, zarr
    z = remote.assets()[FIRST][2]; far, near = zarr.open_group(f'https://dandiarchive.s3.amazonaws.com/zarr/{z}/', mode='r'), zarr.open_group(f'{a.study}/{FIRST}', mode='r')
    assert np.array_equal(far['5'][:], near['5'][:]) and np.array_equal(far['0'][:, 20000:21000, 30000:31000], near['0'][:, 20000:21000, 30000:31000]), 'the image on DANDI differs'
    print('The image opens from DANDI and has the same pixels.')


def shards(a, only='', path=None):
    run(sys.executable, HERE + '/replace.py', a.study, a.before, a.checks, '--only', only, '--go', *(['--at-a-time', '1'] if path else []))
    if path: send(a.study, [path])


def compare(a):
    s, text = remote.compare(a.study, a.checks); print(text, flush=True)
    if s == remote.WRONG: sys.exit('DANDI does not hold the whole study yet. Start again.')
    if s == remote.WAITING: print('Checksum not computed yet: run "remote.py STUDY CHECKS" later, until it says "Complete."')


def one(a):
    shards(a, f'^{re.escape(a.one)}$', a.one); s = remote.state(f'{a.study}/{a.one}', remote.assets()[a.one], E[a.one])
    if s == remote.WRONG: sys.exit(f'{a.one}: size, checksum or files on DANDI are not right.')
    print(f'{a.one}: ' + ('size and checksum on DANDI are right.' if s == remote.RIGHT else 'checksum not computed yet, all files are on DANDI with the right size and MD5.'))


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('study'); A.add_argument('checks'); A.add_argument('--go', action='store_true'); A.add_argument('--before'); A.add_argument('--one'); A.add_argument('--until', choices=STEPS, default='page'); a = A.parse_args(); a.study, a.checks = map(os.path.abspath, (a.study, a.checks))
    E = remote.expected(a.study, a.checks); ok = ready(a)
    if not a.before: STEPS.remove('shards')
    if a.one and (not a.before or a.one not in E): sys.exit('--one needs --before and the path of an OME-Zarr.')
    if not a.go: print('Plan: ' + (a.one or ', '.join(STEPS[:STEPS.index(a.until) + 1])) + '. Nothing sent.'); sys.exit()
    if not ok: sys.exit('Nothing sent.')
    y = a.study + '/dandiset.yaml'; out = a.checks + '/page'
    if not os.path.exists(y): open(y, 'w').write(f'identifier: DANDI:{remote.ID}\n')
    if a.one: one(a); sys.exit()
    meta = [sys.executable, HERE + '/dandi_metadata.py']
    do = dict(ready=lambda: None, people=lambda: run(*meta, '--people-only', out, '--apply'), small=lambda: send(a.study, small(a.study)), shards=lambda: shards(a), first=lambda: first_image(a), rest=lambda: send(a.study, ['rawbids', 'derivatives']),
              compare=lambda: compare(a), page=lambda: run(*meta, a.study, out, '--checks', a.checks, '--apply'))
    for s in STEPS[:STEPS.index(a.until) + 1]: print(f'== {s} {time.strftime("%F %T")}', flush=True); do[s]()
    print('Done.')
