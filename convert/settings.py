"""What the conversion must know about a dataset and cannot measure: the part `convert` of its settings file (../settings/README.md)."""
import json, re, sys


def load(path):
    with open(path) as f: S = json.load(f)
    c = S.get('convert') or {}; e = c.get('no_pixel_size')
    gone = [k for k in ('v', 'dataset', 'subject') if not S.get(k)] + [f'convert.pixel_um.{k}' for k in ('bright', 'dark') if not c.get('pixel_um', {}).get(k)]
    if e: gone += [f'convert.no_pixel_size.{k}' for k in ('um', 'files', 'why') if not e.get(k)]
    if gone: sys.exit(f"{path} does not say: {', '.join(gone)}. See settings/README.md. Nothing was written.")
    if S['v'] != 1: sys.exit(f"{path}: version {S['v']}, this script knows version 1")
    return c


def pixel_size(xml, name, dark, c):
    """(um, None) from the file, or (um, why) where a person gave it. Stops when there is none, or another one than the settings say."""
    m = re.search(r'xmp:PixelWidth="([0-9.]+)" xmp:PixelHeight="([0-9.]+)"', xml)
    if m:
        kind = 'dark' if dark else 'bright'; um, y = float(m[1]), float(m[2]); want = c['pixel_um'][kind]
        if um != y: sys.exit(f'{name}: pixels are not square ({um} x {y} um). Nothing was written.')
        if um != want: sys.exit(f'{name}: the file says {um} um, the settings say {want} um for {kind} field. Find out which is right. Nothing was written.')
        return um, None
    e = c.get('no_pixel_size')
    if not e or name not in e['files']:
        sys.exit(f'{name}: the file has no pixel size. Ask the lab, then list the file in convert.no_pixel_size of the settings, with the size and the reason. Nothing was written.')
    return e['um'], e['why']
