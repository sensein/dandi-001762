"""Every sentence of the README files must have a line in statements.tsv that names its source.

    statements.py OUT     OUT = a study made by make_bids.py (use --stubs or the full build, because the counts are checked too)
"""
import csv, os, re, sys
from make_bids import NOTICE, PART
HERE = os.path.dirname(os.path.abspath(__file__))


def sentences(text):
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    for line in text.split('\n'):
        line = re.sub(r'^- ', '', line.strip())
        if not line or line.startswith(('#', '|--', '| Images')): continue
        yield from ([line] if line.startswith('|') else re.split(r'(?<=[.!?])\**\s+(?=[A-Z*`])', line))


plain = lambda s: re.sub(r'[*\s]+', ' ', s).strip().rstrip('.')
if __name__ == '__main__':
    out = sys.argv[1]; T = list(csv.DictReader(open(HERE + '/statements.tsv'), delimiter='\t')); known = {(r['file'], plain(r['statement'])) for r in T}; used = set(); bad = 0
    texts = {'README.md': open(out + '/README.md').read() + '\n' + '\n'.join(PART.values())} | {f: open(f'{out}/{f}').read() for f in ('rawbids/README.md', 'derivatives/stack/README.md')}
    texts |= {f: open(f'{out}/{f}').read() for f in (f'derivatives/{k}/README.md' for k in PART) if os.path.exists(f'{out}/{f}')}
    T = [r for r in T if not (r['file'].startswith('derivatives/') and r['file'] not in texts)]      # parts that this build does not have
    for f, t in texts.items():
        for s in sentences(t.replace(NOTICE, '') if NOTICE else t):      # the source of the notice stands beside it in make_bids.py
            k = (f, plain(s)); used.add(k)
            if k not in known: bad += 1; print('no source:', *k, sep='\t')
    for r in T:
        if r['file'].endswith('README.md') and (r['file'], plain(r['statement'])) not in used: bad += 1; print('no longer in the text:', r['file'], r['statement'], sep='\t')
        if not r['source'] or not r['kind']: bad += 1; print('empty source:', r['statement'])
    print(len(used), 'sentences,', bad, 'problems'); sys.exit(bad > 0)
