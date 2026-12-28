"""Bright-field transforms in the store against the published ones. link_check.py STORE.ome.zarr"""
import json,glob,re,sys
L=json.load(open('../out/bfdf_public/links.json')); S=sys.argv[1].rstrip('/')+'/'; r=[]; have=set()
for f in glob.glob(S+'sample-c19*/zarr.json'):
    a=json.load(open(f))['attributes']; i=a['allineate']['image']
    for t in a['ome']['scene']['coordinateTransformations']:
        if t['type']!='affine': continue
        m=re.search(r'(\d+)([a-z])$',t['output']['name']); b='mr243FS_c19_s%02d%s'%(int(m[1]),m[2]); q=[x for x in L.get(i,[]) if x['bright_field']==b]; have.add(b)
        if not q: print('not public',i,b); continue
        e=[]
        for y,x in((0,0),(40000,0),(0,47000),(40000,47000),(20000,23000)):
            d=[sum(m*v for m,v in zip(R1,(y,x,1)))-sum(m*v for m,v in zip(R2,(y,x,1))) for R1,R2 in zip(t['affine'],q[0]['affine'])]; e.append((d[0]**2+d[1]**2)**.5)
        r.append((max(e),e[0],b))
r.sort(); print(len(r),'median of the largest corner error um',r[len(r)//2],'worst',r[-3:],'at 0,0 median',sorted(x[1] for x in r)[len(r)//2]); print('public, not in store',[x['bright_field'] for v in L.values() for x in v if x['bright_field'] not in have]); print([(k,len(v)) for k,v in L.items() if len(v)>1])
