"""Checks of a store: values against the npz files, pyramid places, bright-field link (dark-field tissue must land on bright-field tissue), template points, texts. check21.py STORE"""
import sys,json,numpy as np,zarr,cv2,re
from maps import O
from scipy import ndimage as ndi
Z=sys.argv[1]; at=lambda p:json.load(open(f'{Z}/{p}/zarr.json' if p else f'{Z}/zarr.json'))['attributes']; R=at('')['allineate']; bad=0
assert at('')['ome']['version']=='0.6'
for s in R['samples']:
    g=s['path']; G=at(g); A=G['allineate']; z=np.load(O+A['image']+'.npz')
    for a in ('ARM','D99','HOMBA'):
        if a not in s['labels']: continue
        L=at(f'{g}/labels/{a}'); v=zarr.open_array(f'{Z}/{g}/labels/{a}/0',mode='r')[:]; bad+=not np.array_equal(v,z[a]); ids=set(np.unique(v).tolist())-{0}; bad+=ids!={p['label-value'] for p in L['ome']['image-label']['properties']}; bad+=not all(k in L['allineate'] for k in('atlas','template')); bad+=not all(p.get('certainty') for p in L['ome']['image-label']['properties'] if p['label-value']<9998)
        for d in L['ome']['multiscales'][0]['datasets']:
            t=d['coordinateTransformations'][0]['transformations']; bad+=abs(t[1]['translation'][0]-(t[0]['scale'][0]-z_px)/2)>1e-6 if (z_px:=json.loads(str(z['info']))['px_um']) else 0
    bf=[t for t in G['ome']['scene']['coordinateTransformations'] if t['type']=='affine']; o=[]
    for t in bf:
        n=re.search(r'(\d+)([nab])$',t['output']['name']); m=cv2.imread(f'../reduced/mask/mr243FS_c19_s{int(n[1]):02d}{n[2]}.png',0)>0; px=.438748; i=np.argwhere(z['ARM']>0)[::997]; y=(i*32+15.5)*json.loads(str(z['info']))['px_um']; B=np.array(t['affine']); q=(y@B[:,:2].T+B[:,2])/px; q=np.rint((q-32)/128).astype(int); ok=((q>=0)&(q<m.shape)).all(1); o.append(round(float((ok&m[tuple(np.where(ok[:,None],q,0).T)]).mean()),3))
    p=zarr.open_array(f'{Z}/{g}/coordinateTransformations/template/0',mode='r')[:]; w=np.isfinite(p[0]); print(g,A['image'],'level',A['level'],A.get('no_place',''),'flag',A['flag'],A['order_by_number'],A['order_by_images'],'| DF tissue on BF tissue',o,'| template points',int(w.sum()),np.nanmin(p,(1,2)).round() if w.any() else '')
import glob,order_state as OS
PUB=json.load(open('../out/bfdf_public/links.json')); nl=0; other=[]
for s in R['samples']:
    a=at(s['path']); im=a['allineate']['image']; want={x['bright_field'][-3:].lstrip('0'):x['affine'] for x in PUB.get(im,[])} if a['allineate']['section']<73 else {}; have={t['output']['name'].split()[-1]:t['affine'] for t in a['ome']['scene']['coordinateTransformations'] if t['type']=='affine'}; nl+=len(have)
    if want: bad+=set(want)!=set(have) or any(not np.allclose(want[k],have[k]) for k in want)
    elif have: other.append(im)
print('bright-field links',nl,'not from the published transforms',other)
nan=[f for f in glob.glob(Z+'/**/zarr.json',recursive=True) if re.search(r'(?<=[\[,: ])(NaN|-?Infinity)(?=[\s,\]}])',re.sub(r'"(\\.|[^"])*"','""',open(f).read()))]; bad+=len(nan); print('files with a number missing',len(nan),nan[:3])
nw=0
import dataset21 as DS
bad+=any(k not in R for k in('status','checked_by_person','License','opens_first','DatasetLinks','template','label_sets','order_groups')); seen=set()
for s in R['samples']:
    G=at(s['path']); A=G['allineate']; sc={c['name'] for c in G['ome']['scene']['coordinateSystems']}; im=s['images']; bad+=[x['space'] for x in im].count('section')!=1 or not {x['space'] for x in im}<=sc or {x['space'] for x in im}!={c for c in sc if c!='LINC template'}; bad+=im[0]['path']!=DS.uri(DS.NEW[A['image']])
    bad+=not {x['path'] for x in im}<=set(A['images_shown']) or any(DS.CS.get(DS.RAW+k[9:])!=v for k,v in A['images_shown'].items()); seen|=set(A['images_shown']); bad+=s.get('order_group')!=A.get('order_group') or (s.get('order_group') is not None and s['section'] not in R['order_groups'][s['order_group']]['sections'])
    bad+=A['status']!=DS.STATUS or A['checked_by_person'] is not False
    for l in s['labels']: q=at(f"{s['path']}/labels/{l}")['allineate']; bad+=q['status']!=DS.STATUS or q['checked_by_person'] is not False
print('images named',len(seen),'of',len(DS.CS),'order groups',len(R['order_groups'])); bad+=len(seen)!=len(DS.CS)
for s in R['samples']:
    A=at(s['path'])['allineate']; k=('F' if 'FS' in A['image'] else 'N',int(re.search(r'_s(\d+)',A['image'])[1])); bad+=(k in OS.GROUP)!=('warning' in A); nw+='warning' in A
print('sections with an order warning',nw); print('problems',bad)
