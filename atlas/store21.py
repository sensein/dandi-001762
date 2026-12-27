"""Labels of the macaque sections in one OME-Zarr 0.6, a group for each section, same layout as the 000108 store. Every atlas is its own label set.
store21.py OUT IMAGE...|all|update IMAGE...   (update: only these sections of an existing store are written again)      needs ../out/maps/<image>.npz, eye.tsv, regions21.py"""
import os,sys,json,shutil,re; from pathlib import Path
import numpy as np,pandas as pd,zarr,ants
from zarr.codecs import BloscCodec,ZstdCodec
from scipy import ndimage as ndi
from maps import O,WM,NA,ST,arm,d99,eyes,DEEPNAMES,images
from levels import F as LF,Fh,N as LN,Nh
import regions21
import order_state as OS
import dataset21 as DS
V='0.6'; OUT=Path(sys.argv[1]); IM=sys.argv[2:]; RT=DS.tables(); E=pd.read_csv(O+'eye.tsv',sep='\t'); PL=pd.read_csv('../out/v2/pieces.tsv',sep='\t'); UP=IM[0]=='update'; IM=IM[1:] if UP else IM; IM=images() if IM==['all'] else IM
def what(img): return ('F' if 'FS' in img else 'N'),int(re.search(r'_s(\d+)',img)[1])
LOOSE={('F',73),('F',74),('N',75)}
FLAG=pd.read_csv('../out/sections_in.tsv',sep='\t',dtype=str,keep_default_na=False)
NAME=DS.NAME; Z=OUT/'sub-MR243/micr'/f'{NAME}.ome.zarr'
um=lambda n:dict(name=n,type='space',unit='micrometer',discrete=False); YX=[um('y'),um('x')]
STATE={1:'tested on this section',2:'tested within 3 levels',3:'not tested'}
CERT={1:(STATE[1],'#1a9850'),2:(STATE[2],'#91cf60'),3:(STATE[3],'#fee08b'),4:('near a border: closer than the border error',"#fc8d59"),5:('near a border between cortical areas: from the atlas only, not seen in the section','#d73027'),6:('white matter','#e6e6e6'),7:('not assigned','#5a5a5a'),8:('gray and white matter of the image do not match the atlas here','#4575b4'),9:('the order of this section is in question: names may be off by one level or more','#b57edc')}
NU,IG=OS.depths({g:'number' for g in OS.G}),OS.depths({g:'images' for g in OS.G})
ERR=dict(deep=.6,cortex=.5)       # mm, assumed where nothing was measured: worst median of the outlines; median of the V1 border points in the calcarine sulcus. Other cortical borders: not measured
TESTED=None
def lev(img):
    q=PL[PL.image==img]
    if len(q): return round(float(q.iloc[0].L),2)
    k,s=what(img); return (LF if k=='F' else LN).get(s,(Fh if k=='F' else Nh).get(s))
def tests():
    """atlas -> number -> (structure, [(image, level, border mm)])"""
    names={'FS'+re.sub('^mr243FS_c19_s','',i) if 'FS' in i else 'Nissl'+re.sub('^mr243Nissl_c09_s','',i):i for i in PL.image.unique()}; T=eyes(); o={a:{} for a in RT}
    for i,a in enumerate(('ARM','D99','HOMBA')):
        for st in sorted(T,key=lambda s:-len(T[s][i] or [])):      # small structures last: they win
            if not T[st][i]: continue
            q=E[(E.atlas==a)&(E.structure==st)]; rows=[(names[s],lev(names[s]),float(g.border.mean()) if g.border.notna().any() else None) for s,g in q.groupby('section')]
            for v in T[st][i]:
                o[a][v]=(st,rows); 
                if a=='ARM': o[a][v+500]=(st,rows)
    return o
def group(p,ome=None,**ours):
    g=zarr.open_group(Z/p,mode='a',zarr_format=3)
    if ome is not None: g.attrs['ome']={'version':V,**ome}
    if ours: g.attrs['allineate']=ours
    return g
def arr(p,v,names,c,fill=0): a=zarr.create_array(Z/p,shape=v.shape,dtype=v.dtype,chunks=v.shape,dimension_names=names,fill_value=fill,zarr_format=3,compressors=c); a[...]=v
def half(a):
    """2 x 2 block -> the most frequent value; ties keep the first"""
    a=np.pad(a,((0,a.shape[0]%2),(0,a.shape[1]%2)),mode='edge'); q=np.stack([a[::2,::2],a[::2,1::2],a[1::2,::2],a[1::2,1::2]]); n=(q[:,None]==q[None]).sum(1); return np.take_along_axis(q,n.argmax(0)[None],0)[0]
def multi(p,a,name,px,F,kind='label',cs='section',step=1):
    ds=[]; k=0; f=F*step; b=a
    while True:
        arr(f'{p}/{k}',b,['y','x'],ZstdCodec(level=19) if kind=='label' else BloscCodec(cname='zstd',clevel=9,shuffle='bitshuffle')); ds.append(dict(path=str(k),coordinateTransformations=[dict(type='sequence',input=dict(path=str(k)),output=dict(name=cs),transformations=[dict(type='scale',scale=[f*px]*2),dict(type='translation',translation=[((f if kind=='label' else F)-1)/2*px]*2)])]))
        if max(b.shape)<=512: return dict(name=name,coordinateSystems=[dict(name=cs,axes=YX)],datasets=ds)
        b=half(b) if kind=='label' else b[::2,::2]; f*=2; k+=1
rgba=lambda c:[int(c[j:j+2],16) for j in(1,3,5)]+[255]
PUB=json.loads(Path('../out/bfdf_public/links.json').read_text())
def bf(img,sec,px):
    """section (dark field, um) -> bright-field image (um): the published transforms (get_bfdf.py); where there is none for the whole image (FS 53), the coarser one of bf2df.py"""
    if sec>=73: return []
    o=[(f"bright field {int(x['bright_field'].split('_s')[1][:-1])}{x['bright_field'][-1]}",x['affine']) for x in PUB.get(img,[])]
    if o: return o
    for q in ('n','a','b'):
        f=Path(f'../out/bf2df/s{sec:02d}{q}_from-BF_to-DF.mat')
        if f.exists():
            t=ants.read_transform(str(f)); r=128*px/56.160; at=lambda y,x:np.array(t.apply_to_point([y,x])); o0=at(0,0); A=np.stack([at(1,0)-o0,at(0,1)-o0],1)/r; s=32*px; o.append((f'bright field {sec}{q}',np.c_[A,o0*1e3+s-A@np.array([s,s])].tolist()))      # /r: the two scans differ in pixel size
    return o
def bright_field_note(img):
    """Says it when the bright-field place does not come from the published transforms (tracer 53)."""
    if not bfnames(img):
        return {}
    if PUB.get(img):
        return {}
    text='The place of the bright-field image is not from derivatives/bfdf. No transform for the whole image is published there. It comes from a coarser fit at 56 um (bf2df.py).'
    return {'bright_field_note':text}
def bfnames(img):
    """(system name, old slide name) of the bright-field images that bf() places"""
    k,sec=what(img)
    if k!='F' or sec>=73: return []
    return [(f"bright field {int(x['bright_field'].split('_s')[1][:-1])}{x['bright_field'][-1]}",x['bright_field']) for x in PUB.get(img,[])] or [(f'bright field {sec}{q}',f'mr243FS_c19_s{sec:02d}{q}') for q in 'nab' if Path(f'../out/bf2df/s{sec:02d}{q}_from-BF_to-DF.mat').exists()]
def gname(img): k,sec=what(img); return f"sample-{'c19' if k=='F' else 'c09'}s{sec:02d}"+re.search(r'_s\d+([ab]?)',img)[1]
SHOWN,_=DS.images([(gname(i),i,bfnames(i)) for i in sorted(images())])
NOTES={'mr243Nissl_c09_s40n':'Without a name: the ventricle; a small strip of cortex on both sides below the corpus callosum, where the template has a gap; the rim of the brainstem; a black scrap at the edge of the slide.',
 'mr243Nissl_c09_s42n':'Without a name: a strip beside the ventricle. The ventricle is long and open in the template and mostly closed in this section, so the atlas has ventricle where the section has tissue. The same strip is there in both orders of the sections.',
 'mr243Nissl_c09_s63n':'Without a name: folia of the cerebellum that are torn and moved outward. They lie where the template has cerebrum or nothing. They were not moved back.'}
def one(img,T):
    series,index,rows=[],[],[]
    z=np.load(O+img+'.npz'); info=json.loads(str(z['info'])); px,F=info['px_um'],info['F']; ser,sec=what(img); fs=ser=='F'; g=gname(img); L=lev(img); mm2=(F*px/1e3)**2; kinds=[]; qg=OS.GROUP.get((ser,sec)); warn=None
    if qg:
        st_=OS.state()[qg]; dw=abs(NU[ser,sec][0]-IG[ser,sec][0]) if (ser,sec) in NU else None; warn=f'The order of this section is in question (group {qg}). The map follows the '+('sample number' if st_=='number' else 'order the images suggest')+'; the other order would move it by '+(f'{dw:.1f} mm' if dw is not None else 'an unknown step')+'. Names may be off by one level or more.'
    fl=FLAG[(FLAG.series.str.contains('FS|tracer') if fs else FLAG.series.str.contains('issl'))&(FLAG.section==str(sec))]; ms0=None
    for a in RT:
        v=z[a]; t=RT[a].set_index('index'); u,c=np.unique(v[v>0],return_counts=True)
        if a=='HOMBA' and not (u<WM).any(): continue
        d=z['dist_'+a]/1e3; b=z['basis_'+a]; ce=np.zeros(v.shape,np.uint8); pr=[]; dc=d99()
        for i,n in zip(u.tolist(),c.tolist()):
            m=v==i; q=t.loc[i]; p={'label-value':i,'name':q['name'],'abbreviation':q.abbreviation,**({w:q[w] for w in('homba_id','uberon_id') if w in q and q[w]!='n/a'}),'area_mm2':round(n*mm2,3)}
            if i>=WM: ce[m]=6 if i==WM else 7; pr.append(p); continue
            st,rs=T[a].get(i,(None,[])); near=[x for x in rs if L is not None and abs(x[1]-L)<=3]; here=[x for x in near if x[1]==L and x[0]==img]; s=1 if here else 2 if near else 3; use=here or near; e=[x[2] for x in use if x[2] is not None]
            cort=(a=='ARM' and i<1000) or (a=='D99' and not dc.group[i] and not re.search(DEEPNAMES,dc['name'][i])); er=round(max(e),2) if e else None; k=er or (ERR['cortex'] if cort else ERR['deep'])
            ce[m]=s; nb=m&(d<k); ce[nb&(b!=1)]=4; ce[nb&(b==1)]=5; ed=m&(d*1e3<=F*px*1.5)
            p.update(certainty=STATE[s] if not qg else 'order in question; '+STATE[s],tested_as=st if s<3 else 'n/a',border_error_mm=er,border_from_atlas_only=round(float((b[ed]==1).mean()),2) if ed.any() else 0.)
            for w in ('side','part','group','subgroup','level1_name','level2_name','level3_name','level4_name','level5_name'):
                if w in q and q[w]!='n/a': p[w]=q[w]
            if a=='ARM': p['parents']=[int(q[f'level{j}']) for j in range(1,6)]
            pr.append(p); rows.append(dict(section=g,image=img,atlas=a,index=i,name=q['name'],area_mm2=p['area_mm2'],certainty=p['certainty'],tested_as=p['tested_as'],border_error_mm=er if er is not None else 'n/a',border_from_atlas_only=p['border_from_atlas_only']))
        if qg: ce[(ce>=1)&(ce<=3)]=9
        if 'dis_'+a in z: ce[z['dis_'+a]&(v>0)&(v!=NA)]=8
        for nm,x,col,props in ((a,v,{i:t.color[i] for i in u.tolist()},pr),('certainty-'+a,ce,{i:c_[1] for i,c_ in CERT.items()},[{'label-value':i,'name':c_[0]} for i,c_ in CERT.items() if (ce==i).any()])):
            ids=[p['label-value'] for p in props]; m_=multi(f'{g}/labels/{nm}',x,nm,px,F); ms0=ms0 or json.loads(json.dumps(m_)); il=dict(colors=[{'label-value':i,'rgba':rgba(col[i])} for i in ids],properties=props,source=dict(image=None)); il.pop('source')
            group(f'{g}/labels/{nm}',{'multiscales':[m_],'image-label':il},Description=(f"Regions of {DS.SETS[a]['title']} fitted to this section by software, not checked by a person" if nm==a else f"Certainty of the {DS.SETS[a]['title']} regions. Not a check by a person"),status=DS.STATUS,checked_by_person=False,template=DS.TEMPLATE['name'],atlas=DS.SETS[a]['title'],**({} if nm==a else dict(border_error_assumed_mm=ERR))); kinds.append(nm); series.append(f'{g}/labels/{nm}')
        m_=multi(f'{g}/distance/{a}',(np.minimum(z['dist_'+a][::4,::4],65500)//20*20).astype(np.uint16),'distance to the nearest border, um, in steps of 20',px,F,'image',step=4); group(f'{g}/distance/{a}',{'multiscales':[m_]})
    group(f'{g}/distance'); group(f'{g}/labels',dict(labels=kinds)); ms0['name']=g
    for q in ms0['datasets']: q['path']=f'labels/ARM/{q["path"]}'; q['coordinateTransformations'][0]['input']['path']=q['path']
    pt=np.round(z['points'][:,::2,::2]*250)/250; s=2*ST*F*px; tr=(F-1)/2*px; tp=f'{g}/coordinateTransformations/template'; ax3=[dict(um('x'),longName='right'),dict(um('y'),longName='front'),dict(um('z'),longName='up')]
    group(f'{g}/coordinateTransformations'); group(tp,dict(multiscales=[dict(name='template',coordinateSystems=[dict(name='section',axes=[dict(name='c',type='coordinate',discrete=True),*YX])],datasets=[dict(path='0',coordinateTransformations=[dict(type='sequence',input=dict(path='0'),output=dict(name='section'),transformations=[dict(type='scale',scale=[1.,s,s]),dict(type='translation',translation=[0.,tr,tr])])])])]),Description='Point of the LINC template (x right, y front, z up, um) for points of the section. NaN outside the tissue.'); arr(tp+'/0',(pt*1e3).astype(np.float32),['c','y','x'],BloscCodec(cname='zstd',clevel=9,shuffle='bitshuffle'),float('nan'))
    B=bf(img,sec,px) if fs else []
    group(g,dict(multiscales=[ms0],scene=dict(coordinateSystems=[dict(name='section',axes=YX),*[dict(name=n,axes=YX) for n,_ in B],dict(name='LINC template',axes=ax3)],coordinateTransformations=[*[dict(type='identity',input=dict(path=f'labels/{k}',name='section'),output=dict(name='section')) for k in kinds],*[dict(type='affine',name='same tissue in bright field',input=dict(name='section'),output=dict(name=n),affine=A) for n,A in B],dict(type='coordinates',name='place in the template',input=dict(name='section'),output=dict(name='LINC template'),path='coordinateTransformations/template',interpolation='linear')])),
        status=DS.STATUS,checked_by_person=False,image=img,images_shown=SHOWN[g][1],series='tracer' if fs else 'Nissl',section=sec,level=L,**({} if info['pieces'] else dict(no_place='loose pieces, no place in the template' if (ser,sec) in LOOSE else 'lower medulla: the template ends above it')),pieces=info['pieces'],**bright_field_note(img),**(dict(not_assigned_note=NOTES[img]) if img in NOTES else {}),**(dict(pixel_size='not in the image file; 0.438748 um as in the other sections is assumed') if info.get('px_assumed') else {}),**(dict(warning=warn,order_group=qg,order_used=OS.state()[qg],depth_by_number_mm=NU.get((ser,sec),[None])[0],depth_by_images_mm=IG.get((ser,sec),[None])[0]) if qg else {}),order_by_number=sorted(set(fl.order),key=int),order_by_images=sorted(set(fl.order_by_images),key=int),flag=sorted({x for x in fl.flag if x not in('','n/a')}))
    index.append(dict(path=g,sample=g[7:],series='tracer' if fs else 'Nissl',section=sec,labels=kinds,images=SHOWN[g][0],**(dict(order_group=qg) if qg else {}))); print(g,kinds,flush=True); return series,index,rows
if __name__=='__main__':
    from joblib import Parallel,delayed
    T=tests()
    if UP:
        gone=[json.loads((Z/x['path']/'zarr.json').read_text())['attributes']['allineate']['image'] for x in json.loads((Z/'zarr.json').read_text())['attributes']['allineate']['samples']]; old=[x['path'] for x,i in zip(json.loads((Z/'zarr.json').read_text())['attributes']['allineate']['samples'],gone) if i in IM]; assert len(old)==len(IM)
        for p in old: shutil.rmtree(Z/p)
        X=[one(i,T) for i in sorted(IM)]; r=pd.read_csv(OUT/'regions_by_section.tsv',sep='\t',keep_default_na=False); pd.concat([r[~r.section.isin(old)],pd.DataFrame(sum((x[2] for x in X),[]))]).to_csv(OUT/'regions_by_section.tsv',sep='\t',index=False)
        root=json.loads((Z/'zarr.json').read_text()); new={x['path']:x for y in X for x in y[1]}; L=root['attributes']['allineate']['samples']; L[:]=[new.get(x['path'],x) for x in L]; (Z/'zarr.json').write_text(json.dumps(root,separators=(',',':')))
        for p in old:
            for q in (Z/p).rglob('zarr.json'): q.write_text(json.dumps(json.loads(q.read_text()),separators=(',',':')))
        print('updated',old); sys.exit()
    shutil.rmtree(Z,ignore_errors=True); group('',{}); X=Parallel(int(os.environ.get('JOBS','4')))(delayed(one)(i,T) for i in sorted(IM)); series,index,rows=[sum((x[k] for x in X),[]) for k in range(3)]
    group('OME',dict(series=series)); group('',{'bioformats2raw.layout':3},Description='Regions of public atlases on the sections of this brain, fitted by software, not checked by a person. Each atlas is its own label set.',status=DS.STATUS,checked_by_person=False,License='CC-BY-4.0',opens_first='ARM',DatasetLinks=DS.LINKS,template=DS.TEMPLATE,label_sets=DS.SETS,samples=index,order_groups=DS.order_groups(),order_note='All sections follow their sample numbers. For ten groups the images suggest another order; each of these sections carries a warning and both depths. The people who cut the brain will be asked.')
    for a,t in RT.items():
        f=Z/'OME/segment_properties'/a/'info'; f.parent.mkdir(parents=True,exist_ok=True); pr=[dict(id='label',type='label',values=t['name'].tolist()),dict(id='abbreviation',type='string',values=[str(x) for x in t.abbreviation]),]+[dict(id=w,type='string',values=[str(x) for x in t[w]]) for w in ('homba_id','uberon_id','side','group','level1_name','level2_name','level3_name','level4_name','level5_name') if w in t]
        f.write_text(json.dumps({'@type':'neuroglancer_segment_properties','inline':dict(ids=[str(int(i)) for i in t['index']],properties=pr)})); t.to_csv(OUT/f'seg-{a}_dseg.tsv',sep='\t',index=False)
    pd.DataFrame(rows).to_csv(OUT/'regions_by_section.tsv',sep='\t',index=False)
    for q in Z.rglob('zarr.json'): q.write_text(json.dumps(json.loads(q.read_text()),separators=(',',':')))
    n=[p.stat().st_size for p in Z.rglob('*') if p.is_file()]; print(len(n),'files',round(sum(n)/1e6,2),'MB')
