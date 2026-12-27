"""What is on DANDI:001762 now, for dataset21.py and store21.py: checksums and source names of the images, and the texts that will change. Public files only. -> ../published/ (or $PUBLISHED)"""
import json,os,urllib.request; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
O=Path(os.environ.get('PUBLISHED','../published/')); B='https://api.dandiarchive.org/api/'; get=lambda u:urllib.request.urlopen(u).read(); A=[]; u=B+'dandisets/001762/versions/draft/assets/?page_size=1000'
while u: d=json.loads(get(u)); A+=d['results']; u=d['next']
P={a['path']:a['asset_id'] for a in A}; z=sorted(p for p in P if p.startswith('rawbids/') and p.endswith('.ome.zarr'))
def save(p,x): p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(x)
c=ThreadPoolExecutor(8).map(lambda p:json.loads(get(f'{B}assets/{P[p]}/'))['digest']['dandi:dandi-zarr-checksum'],z); save(O/'raw_checksums.json',json.dumps(dict(zip(z,c)),indent=1).encode())
save(O/'scans.tsv',get(f"{B}assets/{P['rawbids/sub-MR243/sub-MR243_scans.tsv']}/download/"))
for p in ['README.md','CHANGES']+[p for p in P if p.startswith('derivatives/stack/')]: save(O/'now'/p,get(f'{B}assets/{P[p]}/download/'))
print(len(z),'images;',sum(1 for p in (O/'now').rglob('*') if p.is_file()),'texts')
