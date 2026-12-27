"""New region maps, rule set of December 27, 2026: every tissue pixel gets the region the atlas has there; certainty is separate data; no limit removes a name.
maps.py eye                      borders against the outlines by eye -> ../out/maps/eye.tsv
maps.py make JOBS IMAGE...|all   -> ../out/maps/<image>.npz"""
import numpy as np,pandas as pd,cv2,json,os,sys,re,csv
from scipy import ndimage as ndi
import labels as L1, labels2 as L2, pose as Q
from levels import level
F=32; ST=4; P=Q.P; O='../out/maps/'; V='v21/'; WM,NA=9998,9999; os.makedirs(O,exist_ok=True); N21='../templates/nmt/v2.1/NMT_v2.1_sym/'; DD='../templates/d99v2/D99_v2.0_dist/'
SETS=('ARM','D99','HOMBA')
DEEPNAMES=r'amygdal|geniculate|claustrum|CA[1-4] sub|fascia dentata|lateral olfactory tract|cortical nucleus|ubiculum'      # D99 regions without a group that are not neocortical areas
def arm():
    """original number -> name, abbreviation, parents (numbers of levels 1 to 6)"""
    k=pd.read_csv(N21+'tables_ARM/ARM_key_all.txt',sep='\t').drop_duplicates('Index').set_index('Index'); up={}
    for r in csv.DictReader(open(N21+'tables_ARM/ARM_key_table.csv')):
        i=[int(r[f'Level_{l}_index']) for l in range(1,7)]; up[i[5]]=i
    return k,up
def d99(): return pd.read_csv(DD+'D99_v2.0_labels_semicolon.txt',sep=';',header=None,names='id abbr name group subgroup'.split(),keep_default_na=False).apply(lambda c:c.str.strip() if c.dtype==object or str(c.dtype).startswith('str') else c).set_index('id')
def cortex(): _,u=arm(); dq=d99(); return dict(ARM=[i for i in u if i<1000],D99=[int(i) for i,g in dq.group.items() if not g and not re.search(DEEPNAMES,dq['name'][i])])
def under(t): _,u=arm(); return [i for i,p in u.items() if t in p]
def eyes():
    D=d99(); n=lambda *q:[int(i) for i,r in D.iterrows() if any(re.search(x,r['name'],re.I) for x in q)]
    return dict(caudate=(under(1053),n('^caudate'),[121,122,123]),putamen=(under(1056),n('^putamen'),[125,126,127,2446]),pallidum=(under(1063),n('^globus pallidus'),[132,133]),GPi=(under(1065),n('^globus pallidus internal'),[133]),STN=(under(1099),n('^subthalamic nuc'),[198]),SN=(under(1206),n('^substantia nigra'),[360]),
      thalamus=(under(1113),[int(i) for i,r in D.iterrows() if r.group=='Thalamus' or 'geniculate' in r['name']],None),LGN=(under(1158),n('^lateral geniculate'),None),hippocampus=(under(1011),n('^CA[1-4]','fascia dentata','^subiculum','^prosubiculum'),None),amygdala=(under(1024),n('amygdal','cortical nucleus','lateral olfactory tract'),None))
def final(key,X,Y,part):
    """template point of every pixel: the deep warp where it lands in subcortex, else the cortical warp. One point for all atlases."""
    D,C=L2.points(key,X,Y,'lincD'),L2.points(key,X,Y,'lincC')
    if part=='hind': return C
    a=L1.vote(V+f'ARM_{part}',D); deep=ndi.binary_opening((a>1000)&(a<WM),iterations=2); w=np.clip(ndi.distance_transform_edt(deep)-ndi.distance_transform_edt(~deep),-6,6)/12+.5; w=np.where(w>.5,1.,0.); return D*w+C*(1-w)
PART=lambda p:{'W':'all','H':'hind'}.get(p,'cer')
def eye():
    import eval2 as E
    E.sets['third']=json.load(open('../out/marks2/marks3.json'))['sections']; E.sets={a:{i:s for i,s in b.items() if os.path.exists(f'../out/pieces/{i}_W.npz')} for a,b in E.sets.items()}; T=eyes(); R=[]
    for i,(name,at) in enumerate((('ARM',V+'ARM_all'),('D99',V+'D99_all'),('HOMBA',V+'HOMBA_BG'))):
        t=E.ev(lambda k,X,Y:final(k,X,Y,'all'),lambda st,pt:None if not T[st][i] else np.isin(L1.vote(at,pt),T[st][i]),('first','second','third')); R.append(t.assign(atlas=name))
    r=pd.concat(R); r.to_csv(O+'eye.tsv',sep='\t',index=False); print(r.groupby(['structure','atlas']).agg(n=('dice','size'),dice=('dice','median'),border=('border','median'),worst=('border','max'),missed=('border',lambda x:int(x.isna().sum()))).round(2).to_string())
def images():
    """one image for each section: dark field or Nissl, and the only bright-field one without dark field (29)"""
    b=[os.path.basename(p)[:-4] for p in pd.read_csv('../../info/images.tsv',sep='\t').path]; return sorted(i for i in b if 'DF' in i or 'Nissl' in i or i=='mr243FS_c19_s29n')
def one(img):
    CORT=cortex(); IM=pd.read_csv('../../info/images.tsv',sep='\t'); r0=IM[IM.path.str.endswith('/'+img+'.jp2')].iloc[0]; PL=pd.read_csv('../out/v2/pieces.tsv',sep='\t'); q=PL[PL.image==img]; Wd,Hd=int(r0.width_px),int(r0.height_px); h,w=-(-Hd//F),-(-Wd//F); px=float(r0.pixel_um); apx=not px>0; px=.438748 if apx else px      # images.tsv: no size in the file, the size of the other sections is assumed
    mf=f'../reduced/mask/{img}.png'
    if os.path.exists(mf): mask=cv2.imread(mf,0)>0
    else: g0=cv2.GaussianBlur(cv2.imread(f'../reduced/r128/{img}.png').max(2).astype(np.float32),(0,0),1.5); mask=ndi.binary_fill_holes(ndi.binary_opening(g0>max(4,.15*np.percentile(g0,99)),iterations=2))      # loose pieces in dark field have no mask of their own
    wd=mask.shape[1]; gy,gx=np.meshgrid(np.arange(0,h+ST,ST),np.arange(0,w+ST,ST),indexing='ij'); fx,fy=gx*F+(F-1)/2,gy*F+(F-1)/2; X=(wd-1-(fx-32)/128+.5)*P; Y=((fy-32)/128+.5)*P       # same frame as publish.py
    yy,xx=np.meshgrid(np.arange(h)/ST,np.arange(w)/ST,indexing='ij'); up=lambda c:ndi.map_coordinates(c,[yy,xx],order=1); near=lambda a:cv2.remap(cv2.GaussianBlur(a.astype(np.float32),(0,0),.8),((np.arange(w)[None]*F+15.5-32)/128).astype(np.float32).repeat(h,0),((np.arange(h)[:,None]*F+15.5-32)/128).astype(np.float32).repeat(w,1),1)>.5
    tis=near(mask); out={s:np.where(tis,NA,0).astype(np.uint16) for s in SETS}; ext={s:np.zeros((h,w),bool) for s in SETS}; dis={a:np.zeros((h,w),bool) for a in('ARM','D99')}; side=np.zeros((h,w),np.uint8); info=[]; best=np.full((h,w),False); PT=np.full((3,)+X.shape,np.nan,np.float32)
    for r in q.itertuples():
        key=f'{img}_{r.piece}'; pm=np.load(f'../out/pieces/{key}.npz')['m'][:,::-1]; m=near(ndi.binary_dilation(pm,iterations=3))&tis&~best; best|=m; b=ndi.find_objects(m.astype(np.uint8))
        if not b: continue
        s=b[0]; k=PART(r.piece); pt=np.stack([up(c)[s] for c in final(key,X,Y,k)]).astype(np.float32); mm=m[s]; right=pt[0]>0; g_=np.stack(final(key,X,Y,k)).astype(np.float32); on=cv2.dilate(m.astype(np.uint8),np.ones((2*ST+1,)*2,np.uint8))[::ST,::ST]>0; on=np.pad(on,((0,X.shape[0]-on.shape[0]),(0,X.shape[1]-on.shape[1])),mode="edge"); PT=np.where(on&np.isnan(PT[0]),g_,PT)
        for a in SETS:
            v=L1.vote(V+(f'{a}_{k}' if a!='HOMBA' else 'HOMBA_BG'),pt)
            if a=='ARM': v=np.where((v>0)&(v<WM)&right,v+500,v)
            out[a][s]=np.where(mm,np.where(v>0,v,NA),out[a][s])
            if a!='HOMBA': ext[a][s]|=mm&(L1.vote(V+f'{a}_{k}_ext',pt)>0)
        if r.piece!='H':      # gray and white matter as the image shows them, against the atlas; thin rims (under 0.5 mm) are border error, not counted
            g0=np.load(f'../out/pieces/{key}.npz')['g'][:,::-1].astype(np.float32)/255; gi=cv2.remap(cv2.GaussianBlur(g0,(0,0),1.2),((np.arange(w)[None]*F+15.5-32)/128).astype(np.float32).repeat(h,0),((np.arange(h)[:,None]*F+15.5-32)/128).astype(np.float32).repeat(w,1),1)[s]; deepin=ndi.distance_transform_edt(np.pad(mm,1))[1:-1,1:-1]*F*px/1e3>.4; el=cv2.getStructuringElement(2,(35,35))
            for a in ('ARM','D99'):
                v=out[a][s]; cx=mm&np.isin(v,CORT[a]); wm=mm&(v==WM)
                if cx.sum()<2000 or wm.sum()<2000: continue
                th=(np.median(gi[cx])+np.median(gi[wm]))/2; q=((wm&(gi>th))|(cx&(gi<th)&deepin)).astype(np.uint8); dis[a][s]|=cv2.morphologyEx(q,cv2.MORPH_OPEN,el)>0
        side[s]=np.where(mm,np.where(right,2,1),side[s]); info.append(dict(piece=r.piece,level=round(float(r.L),2),depth_mm=round(float(r.w),2),depth_sd_mm=round(float(r.w_sd),2)))
    mmp=F*px/1e3; D={}; B={}; 
    for a in SETS:
        v=out[a].astype(int); isc=np.isin(v,CORT.get(a,[])); e=np.zeros(v.shape,np.uint8)     # kind of border at each border pixel: 1 between cortical areas, 2 tissue or gray/white, 3 between others
        for ax in (0,1):
            x,y=(v[1:],v[:-1]) if ax==0 else (v[:,1:],v[:,:-1]); c1,c2=(isc[1:],isc[:-1]) if ax==0 else (isc[:,1:],isc[:,:-1]); df=x!=y; t=np.where(df,np.where(c1&c2,1,np.where((x==0)|(y==0)|(x==WM)|(y==WM),2,3)),0).astype(np.uint8)
            for sl in ((slice(1,None),slice(None,-1)) if ax==0 else ((slice(None),slice(1,None)),(slice(None),slice(None,-1)))): e[sl]=np.maximum(e[sl],t)
        d,ix=ndi.distance_transform_edt(e==0,return_indices=True); D[a]=np.where(v>0,np.minimum(d*mmp*1e3,65535),0).astype(np.uint16); B[a]=np.where(v>0,e[tuple(ix)],0).astype(np.uint8)
    np.savez_compressed(O+img+'.npz',points=PT,**out,**{'dist_'+a:D[a] for a in SETS},**{'basis_'+a:B[a] for a in SETS},**{'ext_'+a:ext[a] for a in SETS},**{'dis_'+a:dis[a] for a in dis},side=side,info=json.dumps(dict(px_um=px,px_assumed=apx,F=F,shape=[Hd,Wd],pieces=info)))
    n=tis.sum(); st=[]
    for a in SETS:
        v=out[a][tis]; z,c=np.unique(v,return_counts=True); lab=(z>0)&(z<WM); fo=len({(i-500 if a=='ARM' and i%1000>=500 else i) for i in z[lab]}); ar=c*mmp**2; st.append(dict(image=img,set=a,regions=fo,regions_with_side=int(lab.sum()),share_region=round(c[lab].sum()/n,3),share_white=round(c[z==WM].sum()/n,3),share_not_assigned=round(c[z==NA].sum()/n,3),share_extended=round(float(ext[a][tis].mean()),3),share_image_disagrees=round(float(dis[a][tis].mean()),3) if a in dis else None,smallest_mm2=round(float(ar[lab].min()),3) if lab.any() else None))
    return st
if __name__=='__main__':
    if sys.argv[1]=='eye': eye()
    else:
        from joblib import Parallel,delayed
        L=sys.argv[3:]; L=images() if L==['all'] else L; L=images()[int(L[0][5:].split('/')[0])::int(L[0].split('/')[1])] if L[0].startswith('part:') else L      # part:3/16 = every 16th image from the third
        t=pd.DataFrame(sum(Parallel(int(sys.argv[2]))(delayed(one)(i) for i in L),[])); t.to_csv(O+f"stats_{os.environ.get('TAG','test')}.tsv",sep='\t',index=False); print(t.to_string())
