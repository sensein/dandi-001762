"""Dry run of the upload to DANDI:001762 (draft) in two steps. Reads the public file list and local files only; changes nothing. upload_plan.py DRAFT_FOLDER STORE.ome.zarr OUT.tsv
DRAFT_FOLDER has step1/ and step2/. Step 1 adds the new labels and replaces README.md and CHANGES. Step 2, after the page reads the new labels: removes derivatives/atlas and replaces the order table and texts."""
import json,sys,csv,os,urllib.request,collections; from pathlib import Path
D,Z,out=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]; A=[]; u='https://api.dandiarchive.org/api/dandisets/001762/versions/draft/assets/?page_size=1000'
while u: d=json.loads(urllib.request.urlopen(u).read()); A+=d['results']; u=d['next']
P={a['path']:a for a in A}; OLDT=('seg-CHARMSARM_dseg.tsv','stack.tsv','stack.json'); R=[]; add=lambda *x:R.append(dict(zip(('step','action','path','size_bytes','files','note'),x))); new='derivatives/labels/sub-MR243/micr/sub-MR243_desc-labels_dseg.ome.zarr'
f=[p for p in Z.rglob('*') if p.is_file()]; add(1,'replace' if new in P else 'add',new,sum(p.stat().st_size for p in f),len(f),'all sections in one OME-Zarr 0.6')
for n in (1,2):
    d=D/f'step{n}'
    for p in sorted(x for x in d.rglob('*') if x.is_file()):
        if '.ome.zarr' in str(p): continue
        q=str(p.relative_to(d)); add(n,'replace' if q in P else 'add',q,p.stat().st_size,1,f"old size {P[q]['size']}" if q in P else '')
for q in sorted(P):
    if q.startswith('derivatives/atlas/'): add(2,'remove',q,P[q]['size'],'folder' if P[q]['zarr'] else 1,'old map' if q.startswith('derivatives/atlas/sub-') or q.split('/')[-1] in OLDT else 'TEXT of the old folder, not a map')
done={r['path'] for r in R}; k=[a for p,a in P.items() if p not in done]; add('','keep','rawbids/, derivatives/bfdf/ and '+', '.join(sorted(a['path'] for a in k if not a['path'].startswith(('rawbids/','derivatives/bfdf/')))),sum(a['size'] for a in k),len(k),'not touched')
w=csv.DictWriter(open(out,'w'),R[0].keys(),delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(R); c=collections.defaultdict(lambda:[0,0])
for r in R: c[r['step'],r['action']][0]+=1; c[r['step'],r['action']][1]+=int(r['size_bytes'] or 0)
print(dict(c)); print('on DANDI',len(A),'accounted for',len([q for q in P if q in done])+len(k))
