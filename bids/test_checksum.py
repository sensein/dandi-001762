"""What the upload scripts do with an image whose checksum DANDI has not computed yet. Uses a stand-in for DANDI and sends nothing.

    python -m unittest test_checksum
"""
import argparse, contextlib, hashlib, io, os, tempfile, unittest
from unittest import mock
os.environ.setdefault('STACK_DIR', '.')
import remote, replace, upload
from dandi.files.zarr import UploadStatus
from dandi.support.digests import get_dandietag

Z, T, SUM = 'rawbids/a.ome.zarr', 'README.md', 'f' * 32 + '-2--9'
md5 = lambda b: hashlib.md5(b).hexdigest()


def write(root, F):
    for p, b in F.items(): os.makedirs(os.path.dirname(f'{root}/{p}'), exist_ok=True); open(f'{root}/{p}', 'wb').write(b)


class Dandi:
    """one text and one image; answers like the API, also to the client of replace.py"""
    def __init__(s, files, checksum=None, deferred=True, after=None): s.files, s.checksum, s.deferred, s.after, s.text, s.asked = dict(files), checksum, deferred, after, {}, 0

    def get(s, url):
        if '/assets/' in url:
            size = sum(map(len, s.files.values())) if s.checksum else 0
            return dict(next=None, results=[dict(path=T, zarr=None, **s.text), dict(path=Z, zarr='id', size=size, metadata=dict(digest={'dandi:dandi-zarr-checksum': s.checksum}))])
        if '/files/' in url: return dict(next=None, results=[dict(Key=p, Size=len(b), ETag=f'"{md5(b)}"') for p, b in s.files.items()])
        s.asked += 1; return dict(status='Complete' if s.checksum else 'Uploaded', checksum=s.checksum, ingestion_deferred_until='2026-01-01T00:00:00Z' if s.deferred else None)

    def post(s, url, json=None):
        if url.endswith('/finalize/'): s.checksum = s.after; return
        s.checksum = None; return [x['path'] for x in json]

    def delete(s, url, json): [s.files.pop(x['path']) for x in json]

    def put(s, storage, _, path, item): s.files[path] = open(item.filepath, 'rb').read(); assert md5(s.files[path]) == item.digest; return mock.Mock(status=UploadStatus.SUCCESS)


class Checksum(unittest.TestCase):
    def setUp(s):
        t = tempfile.TemporaryDirectory(); s.addCleanup(t.cleanup); s.new, s.old, s.checks = (f'{t.name}/{k}' for k in ('new', 'old', 'checks')); os.mkdir(s.checks)
        s.N = {'0/zarr.json': b'{"new": 1}', '0/c/0/0/0': b'all pixels'}; s.O = {'0/zarr.json': b'{"old": 1}', '0/c/0/0/0': b'all', '0/c/0/0/1': b'pixels'}
        write(f'{s.new}/{Z}', s.N); write(f'{s.old}/{Z}', s.O); write(s.new, {T: b'text'}); size = sum(map(len, s.N.values()))
        write(s.checks, {'zarr_checksums.tsv': f'path\tdandi_zarr_checksum\tfiles\tbytes\n{Z}\t{SUM}\t{len(s.N)}\t{size}\n'.encode(),
                         'sha256sums.txt': ''.join(f'{hashlib.sha256(b).hexdigest()}  {p}\n' for p, b in [(T, b'text'), *((f'{Z}/{p}', b) for p, b in s.N.items())]).encode()})
        s.a = argparse.Namespace(study=s.new, before=s.old, checks=s.checks, one=Z); upload.E = remote.expected(s.new, s.checks)

    def dandi(s, *a, sha=True, etag=None, **k):
        d = Dandi(*a, **k); d.text = dict(size=4, metadata=dict(digest={'dandi:sha2-256': hashlib.sha256(b'text').hexdigest() if sha else None, 'dandi:dandi-etag': etag or get_dandietag(f'{s.new}/{T}').as_str()}))
        for p in (mock.patch.object(remote, 'get', d.get), mock.patch('time.sleep')): p.start(); s.addCleanup(p.stop)
        return d

    def compare(s): return remote.compare(s.new, s.checks)

    def test_right(s): s.dandi(s.N, SUM); s.assertEqual(s.compare()[0], remote.RIGHT)

    def test_waiting(s): s.dandi(s.N); state, text = s.compare(); s.assertEqual(state, remote.WAITING); s.assertIn('1 with "checksum not computed yet"', text); s.assertNotIn('another', text)

    def test_other_checksum(s): s.dandi(s.N, 'e' * 32 + '-2--9'); state, text = s.compare(); s.assertEqual(state, remote.WRONG); s.assertIn('with another checksum', text)

    def test_no_checksum_and_wrong_files(s):
        for F in ({**s.N, '0/c/0/0/0': b'ALL PIXELS'}, {**s.N, '0/c/0/0/0': b'all'}, {'0/zarr.json': s.N['0/zarr.json']}, {**s.N, '0/c/0/0/1': b'old shard'}, {}):
            with s.subTest(F): s.dandi(F); s.assertEqual(s.compare()[0], remote.WRONG)

    def test_single_file(s):
        s.dandi(s.N, SUM, sha=False); s.assertEqual(s.compare()[0], remote.WAITING)
        s.dandi(s.N, SUM, sha=False, etag='0' * 32 + '-1'); s.assertEqual(s.compare()[0], remote.WRONG)

    def test_upload_goes_on(s):
        out = io.StringIO()
        with contextlib.redirect_stdout(out): s.dandi(s.N); upload.compare(s.a)
        s.assertIn('Checksum not computed yet', out.getvalue())
        s.dandi(s.N, 'e' * 32 + '-2--9')
        with contextlib.redirect_stdout(out), s.assertRaises(SystemExit): upload.compare(s.a)

    def test_upload_one(s):
        out = io.StringIO()
        with mock.patch.object(upload, 'shards'), contextlib.redirect_stdout(out):
            s.dandi(s.N); upload.one(s.a); s.assertIn('checksum not computed yet', out.getvalue())
            s.dandi(s.N, SUM); upload.one(s.a); s.assertIn('are right', out.getvalue())
            for d in (dict(checksum='e' * 32 + '-2--9'), dict(files=s.O)):
                s.dandi(**{'files': s.N, **d})
                with s.assertRaises(SystemExit): upload.one(s.a)

    def replaced(s, **k):
        d = s.dandi(s.O, **k); send, gone = replace.plan(Z, 'id', s.new, s.old)
        with mock.patch('dandi.files.zarr._upload_zarr_file', d.put): return d, replace.replace(d_client(d), None, Z, 'id', s.new, send, gone, SUM)

    def test_replace(s):
        d, text = s.replaced(after=SUM); s.assertEqual(d.files, s.N); s.assertIn('checksum right', text)
        d, text = s.replaced(); s.assertEqual(d.files, s.N); s.assertIn('checksum not computed yet', text); s.assertEqual(d.asked, 1)      # no waiting when DANDI says that it comes later
        d, text = s.replaced(deferred=False); s.assertIn('checksum not computed yet', text)
        with s.assertRaisesRegex(AssertionError, 'other checksum'): s.replaced(after='e' * 32 + '-2--9')

    def test_delete_that_worked_with_an_error(s):
        from requests import HTTPError
        def error(code, text): return HTTPError(text, response=mock.Mock(status_code=code))
        for some in (1, 2):      # all files or only the first are gone when the error comes
            with s.subTest(some):
                F = {**s.N, '0/c/0/0/1': b'a', '0/c/0/0/2': b'b'}; d = s.dandi(F); calls = []
                def delete(url, json):
                    calls.append([x['path'] for x in json])
                    if len(calls) == 1: d.delete(url, json[:3 - some]); raise error(400, '["File zarr/id/0/c/0/0/1 does not exist."]')
                    d.delete(url, json)
                replace.delete(mock.Mock(delete=delete), Z, 'id', ['0/c/0/0/1', '0/c/0/0/2']); s.assertEqual(d.files, s.N); s.assertEqual(calls[1:], [['0/c/0/0/2']] if some == 2 else [])
        for code, text in ((400, 'other'), (403, 'does not exist'), (500, 'Server Error')):
            with s.assertRaises(HTTPError): replace.delete(mock.Mock(delete=mock.Mock(side_effect=error(code, text))), Z, 'id', ['0/c/0/0/1'])


def d_client(d): return mock.Mock(get=d.get, post=d.post, delete=d.delete)


if __name__ == '__main__': unittest.main()
