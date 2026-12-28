"""The published transforms between bright and dark field (DANDI:001762, derivatives/bfdf; finer than ../out/bf2df). -> ../out/bfdf_public/links.json: dark-field image -> [bright-field image, affine (y, x), um, error p90 um]"""
import json,urllib.request,csv,re,os
os.makedirs('../out/bfdf_public',exist_ok=True)
from concurrent.futures import ThreadPoolExecutor
get=lambda u:urllib.request.urlopen(u).read().decode(); B='https://api.dandiarchive.org/api/'; A=[]; u=B+'dandisets/001762/versions/draft/assets/?page_size=1000'
while u: d=json.loads(get(u)); A+=d['results']; u=d['next']
P={a['path']:a for a in A}; T=lambda p:get(f"{B}assets/{P[p]['asset_id']}/download/")
sc=list(csv.DictReader(T('rawbids/sub-MR243/sub-MR243_scans.tsv').split('\n'),delimiter='\t')); print(list(sc[0].items())[:12])
col=[c for c in sc[0] if 'jp2' in str(sc[0][c])]; col=col[0] if col else None; old={r['filename'].split('/')[-1]:r[col].split('/')[-1][:-4] for r in sc} if col else {}
fs=[p for p in P if p.startswith('derivatives/bfdf/sub-MR243') and p.endswith('.json')]; o={}
for t in ThreadPoolExecutor(8).map(lambda p:json.loads(T(p)),fs):
    if 'InverseAffineMicrometer' not in t: print('several transforms or none:',t['SourceImage'].split('/')[-1],json.dumps({k:v for k,v in t.items() if k not in('Description','PixelCenter','Direction')})[:900]); continue
    b,d=[old[t[k].split('/')[-1]] for k in('SourceImage','TargetImage')]; (a,c,e),(f,g,h)=t['InverseAffineMicrometer']; o.setdefault(d,[]).append(dict(bright_field=b,affine=[[g,f,h],[c,a,e]],p90_um=t['ErrorOnUnusedWindows'].get('p90_um'),quality=t.get('Quality')))      # stored as x, y -> y, x
json.dump({k:sorted(v,key=lambda x:x['bright_field']) for k,v in sorted(o.items())},open('../out/bfdf_public/links.json','w'),indent=1); print(len(fs),'transforms,',len(o),'dark-field images')
