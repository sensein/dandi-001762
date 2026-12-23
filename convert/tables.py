"""Facts about the .jp2 files, read from the files themselves. Writes two tables:

    tables.py [output folder, default $STACK_DIR/info]
    manifest.tsv   path, size, sha256
    images.tsv     size in pixels, pixel size, wavelet, and what the scanner wrote (empty if the file has no such metadata)
"""
import csv, glob, hashlib, html, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from j2kinfo import info

B = os.path.join(os.path.abspath(os.environ['STACK_DIR']), 'original/')


def one(p):
    i = info(p); head = open(p, 'rb').read(i['cs'][0]).decode('utf8', 'replace')
    for _ in range(3): head = html.unescape(head)
    g = lambda r: next((v.strip() for v in re.findall(r, head) if v.strip()), '')
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    k = re.match(r'Compression\D*([\d.]+)', i.get('com', '')) or re.search(r'Compression\D*([\d.]+)', open(p, 'rb').read(i['first_sot'] + 200)[i['cs'][0]:].decode('latin1'))
    n = p[len(B):]; scan = g(r'<AcquisitionDateAndTime>([^<]+)')
    return (dict(path=n, size=i['size'], sha256=h.hexdigest()),
            dict(path=n, width_px=i['W'], height_px=i['H'], pixel_um=g(r'xmp:PixelWidth="([\d.]+)"'), wavelet='5-3 reversible' if i['wt'] else '9-7 lossy', compression_ratio=k[1] if k else '',
                 measured_ratio=round(i['W'] * i['H'] * 3 / i['size'], 1), scenes_in_scan=len(set(re.findall(r'<Scene Index="(\d+)"', head))) or '', scanned_utc=scan, source_czi=os.path.basename(g(r'Info:SourceFiles\?([^?]+)').replace('\\', '/')),
                 scanner=g(r'Device:Name\?([^?]+)'), software=' '.join(next(iter(re.findall(r'<Application>\s*<Name>([^<]+)</Name>\s*<Version>([^<]+)', head)), ())), objective=g(r'<ObjectiveName>([^<]+)'), magnification=g(r'<NominalMagnification>([^<]+)'),
                 numerical_aperture=g(r'<LensNA>([^<]+)'), immersion=g(r'<Immersion>([^<]+)'), camera=g(r'<CameraName>([^<]+)'), contrast=g(r'<ContrastMethod>([^<]+)'),
                 scan_compression=g(r'<OriginalCompressionMethod>([^<]+)'), scan_quality=g(r'<OriginalEncodingQuality>([^<]+)')))


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else B + '../info'; os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as ex: R = list(ex.map(one, sorted(glob.glob(B + '*/*.jp2'))))
    for k, name in enumerate(('manifest', 'images')):
        with open(f'{out}/{name}.tsv', 'w') as f:
            w = csv.DictWriter(f, R[0][k], delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(r[k] for r in R)
