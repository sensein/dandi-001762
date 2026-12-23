"""Published region maps: one integer image per slide and atlas, only names that passed a test, 9999 = tissue whose region is not assigned. RULE in rule.md.
publish.py jobs [regex]   needs out/v2 (warp_<TAG>.npz, res_<DEEP>_*.npz, res_<CTX>_*.npz), out/tests.json"""
import numpy as np,pandas as pd,cv2,json,os,sys,re,zarr,shutil,pickle,time
from joblib import Parallel,delayed
from scipy import ndimage as ndi
import labels as L1, labels2 as L2, pose as Q
from names import homba
from config import *
F=32; ST=4; NA=9999; P=Q.P
def smooth_field(rng,sh,sig,corr):
    """random displacement, mm, standard deviation sig per axis, correlation length corr (grid points)"""
    a=rng.normal(size=(2,)+tuple(max(4,int(np.ceil(n/corr))+3) for n in sh)); f=np.stack([cv2.resize(x,sh[::-1],interpolation=cv2.INTER_CUBIC) for x in a]); return f/f.std()*sig
def nn(name,pt,sig=0): a,af=L2.atlas(name); return ndi.map_coordinates(a,(pt-af[:3,3].reshape(3,1,1))/np.diag(af)[:3].reshape(3,1,1),order=0,cval=0)
def table():
    """finest volume value -> (group, CHARMSARM value)"""
    r=pd.read_csv('../out/regions.tsv',sep='\t'); m=np.zeros(3000,np.int32); m[:]=NA; m[0]=0
    for q in r.itertuples():
        up={getattr(q,f'level{i}') for i in range(1,7)}|{q.index}; up={int(x) for x in up if x==x}
        if q.index<1000: m[q.index]=246 if q.index==246 else 3001; continue
        for v in(1045,1048,1055,1091,1199,1151,1012,1016): 
            if v in up: m[q.index]=v
        if q.index in(1056,1057): m[q.index]=q.index
        if q.index==1047: m[q.index]=NA; continue      # tail of the caudate: no outline tested it
        if m[q.index]==NA and 1105 in up: m[q.index]=1105
        if 1241 in up: m[q.index]=4001
        elif up&{1163,1205,1280} and m[q.index]==NA: m[q.index]=4002
    m[2001]=2001; return m
TB=None
def tv(name,pt,sig=.2):
    """smooth vote on published values only"""
    global TB
    if TB is None: TB=table()
    k=name+'_pub'
    if k not in L1._C: a,af=L1.atlas(name); L1._C[k]=(TB[np.clip(a,0,2999)],af)
    return L1.vote(k,pt,sig)
def pieces_of(slide):
    """old .jp2 path -> (source image whose section was registered, transform slide pixel -> that image's pixel)"""
    b=os.path.basename(slide)[:-4]
    if 'Nissl' in b or 'DF' in b or b=='mr243FS_c19_s29n': return b,np.eye(2,3)
    s=b.split('_')[-1]; r=[x for x in BFDF if x['bf']==s]
    return (f"mr243FS_c19_{r[0]['df']}",np.array(r[0]['rows'][0]['T'])) if r else (None,None)
def one(slide):
    b=os.path.basename(slide)[:-4]; row=IM.loc[slide]; W,H=int(row.width_px),int(row.height_px); src,T=pieces_of(slide)
    if src is None: return slide,None
    q=PL[(PL.image==src)&~((PL.image=='mr243Nissl_c09_s46a'))]
    if not len(q): return slide,None
    h,w=-(-H//F),-(-W//F); gy,gx=np.meshgrid(np.arange(0,h+ST,ST),np.arange(0,w+ST,ST),indexing='ij'); fx,fy=gx*F+(F-1)/2,gy*F+(F-1)/2; dx,dy=T[0,0]*fx+T[0,1]*fy+T[0,2],T[1,0]*fx+T[1,1]*fy+T[1,2]; wd=cv2.imread(f'../reduced/r128/{src}.png',0).shape[1]; X=(wd-1-(dx-32)/128+.5)*P; Y=((dy-32)/128+.5)*P
    yy,xx=np.meshgrid(np.arange(h)/ST,np.arange(w)/ST,indexing='ij'); up=lambda c,s,o=1: ndi.map_coordinates(c,[yy[s],xx[s]],order=o)
    own=cv2.imread(f'../reduced/mask/{b}.png',0)>0; mx,my=np.meshgrid(((np.arange(w)*F+15.5-32)/128).astype(np.float32),((np.arange(h)*F+15.5-32)/128).astype(np.float32)); tis=cv2.remap(cv2.GaussianBlur(own.astype(np.float32),(0,0),.8),mx,my,1)>.5
    A=np.zeros((h,w),np.uint16); A[tis]=NA; B=A.copy(); side=np.zeros((h,w),np.uint8); full=np.zeros((h,w),np.uint16); PT=np.full((3,)+X.shape,np.nan,np.float32); info=[]; rng=np.random.default_rng(3)
    for r in q.itertuples():
        key=f'{src}_{r.piece}'; z=np.load(f'../out/pieces/{key}.npz'); pm=ndi.binary_dilation(z['m'],iterations=3); Xi,Yi=((X/P-.5).astype(np.float32),(Y/P-.5).astype(np.float32)); rd=lambda im,o=1:ndi.map_coordinates(cv2.remap(im.astype(np.float32),Xi,Yi,o,borderValue=0),[yy,xx],order=1)
        inp=(rd(pm)>.5)&tis; box=ndi.find_objects(inp.astype(np.uint8))
        if not box: continue
        s=box[0]; m=inp[s]; at={'W':'COMB','H':'COMBhind'}.get(r.piece,'COMBcer'); g=rd(cv2.GaussianBlur(z['g'].astype(np.float32)/255,(0,0),1.2))[s]
        sl=(slice(s[0].start//ST,-(-s[0].stop//ST)+1),slice(s[1].start//ST,-(-s[1].stop//ST)+1)); cg=(slice(None),)+sl; ptD=L2.points(key,X,Y,DEEP); ptC=L2.points(key,X,Y,CTX); U3=lambda c:np.stack([up(k,s) for k in c]).astype(np.float32); pD,pC=U3(ptD),U3(ptC)
        D=tv(at,pD); C=tv(at,pC); deep=np.isin(D,DEEPV); V=np.where(deep,D,np.where(np.isin(C,DEEPV),NA,C)); full[s]=np.where(m,L1.vote(at,pC),full[s]); hd=L2.vote('HOMBA_BG',pD); hb=np.where(np.isin(hd,HOMBAV),hd,0)
        # --- steadiness under errors of the size found with the marks
        base=np.where(np.isin(k0:=tv(at,ptD[cg]),DEEPV),k0,0); bc=tv(at,ptC[cg]); hb0=nn('HOMBA_BG',ptD[cg]); hb0=np.where(np.isin(hb0,HOMBAV),hb0,0); okd=np.zeros(base.shape); okc=np.zeros(base.shape); nct=np.zeros(base.shape); okh=np.zeros(base.shape); top=np.clip((Y[sl]-np.percentile(Y[sl],2))/np.ptp(Y[sl]),0,1)<.35
        nb=lambda pt:TB[np.clip(nn(at,pt),0,2999)]; b0,c0=nb(ptD[cg]),nb(ptC[cg]); b0=np.where(np.isin(b0,DEEPV),b0,0)
        for _ in range(DRAWS):
            dw,dp,dt=rng.normal(0,DW),rng.normal(0,TILT),rng.normal(0,TILT/2); e=smooth_field(rng,base.shape,SIG_DEEP,6/(P*F/128*ST)); p=L2.points(key,X[sl]+e[0],Y[sl]+e[1],DEEP,dw,dp,dt); n=nb(p); okd+=np.where(np.isin(n,DEEPV),n,0)==b0; k=nn('HOMBA_BG',p); okh+=np.where(np.isin(k,HOMBAV),k,0)==hb0
            e=smooth_field(rng,base.shape,1.,6/(P*F/128*ST))*np.where(top,SIG_CTX_TOP,SIG_CTX); n=nb(L2.points(key,X[sl]+e[0],Y[sl]+e[1],CTX,dw*1.5,dp,dt)); cc=np.isin(n,(3001,246)); isc=np.isin(c0,(3001,246)); nct+=np.where(isc,cc,1); okc+=np.where(isc,cc&(n==c0),n==c0)     # inside cortex: only draws that stay in cortex can tell one area from another
        full2=lambda a:(lambda o:(o.__setitem__(sl,a/DRAWS*1.),o)[1])(np.zeros(X.shape)); okc=np.where(nct>=DRAWS/3,okc/np.maximum(nct,1)*DRAWS,0); sd,sc,sh=[up(full2(a),s) for a in(okd,okc,okh)]
        # --- image evidence: gray and white matter as seen in this section
        ctx=np.isin(V,(3001,246)); wm=V==2001; gv=g[m&(ctx|wm)]; 
        if len(gv)>500: lo,hi=np.percentile(g[m&wm],50) if (m&wm).any() else .35,np.percentile(g[m&ctx],50) if (m&ctx).any() else .8; th=(lo+hi)/2; 
        else: th=.6
        edge=ndi.distance_transform_edt(np.pad(m,2))[2:-2,2:-2]*F*row.pixel_um/1e3 if row.pixel_um==row.pixel_um else np.full(m.shape,9.); gray=(g>th)|(ctx&(edge<.4));      # the cell-poor outer layer is pale but belongs to cortex
        agree=float((gray[m&(ctx|wm)]==ctx[m&(ctx|wm)]).mean()) if (m&(ctx|wm)).any() else np.nan; sep=float(hi-lo) if len(gv)>500 else np.nan
        qc=QC[(QC.image==src)&(QC.piece==r.piece)].iloc[0]; good=qc.outline_dice>=MIN_OUTLINE and (np.isnan(agree) or agree>=MIN_GRAY) and src not in DAMAGED
        lev=int(r.L); keep=lambda v:(lev>=APPLY[v][0])&(lev<=APPLY[v][1]) if v in APPLY else False; o=np.full(V.shape,NA,np.uint16)
        # visual cortex: only the part around the calcarine sulcus passed the test, not the outer surface of the lobe
        lv,nv=ndi.label((V==246)&m)
        for i,b_ in enumerate(ndi.find_objects(lv),1):
            q_=lv[b_]==i; x_,z_=np.abs(pC[0][b_][q_]).mean(),pC[2][b_][q_].mean()
            if not(z_<18.5 and x_<15.5): V[b_][q_]=3001
        cx=ctx&gray; o[cx]=3001; o[wm&~gray]=2001
        if good and keep(246): o[(V==246)&gray&(sc>=STEADY)]=246
        if r.piece=='H': o[:]=NA; one_={'C':4001,'B':4002}.get(REGION(r.series,r.section,'H')); 
        if r.piece=='H' and one_: o[:]=one_
        elif r.piece=='H': o[(V==4001)&(sc>=STEADY)]=4001; o[np.isin(V,(4002,))&(sc>=STEADY)]=4002
        for v in DEEPV:
            if good and keep(v): o[(V==v)&(sd>=STEADY)]=v
            elif r.piece!='H': o[(V==v)]=NA
        if r.piece!='H': o[deep&(sd<STEADY)]=NA; o[np.isin(V,(4001,4002,NA))]=NA
        # small islands are not claims
        for v in np.unique(o[m]):
            if v in(NA,): continue
            l,n=ndi.label((o==v)&m); a=np.bincount(l.ravel()); bad=a*(F*row.pixel_um/1e3)**2<MIN_AREA; bad[0]=False; o[bad[l]]=NA
        A[s]=np.where(m,o,A[s])
        # HOMBA: own borders where the map has them, HOMBA names on the borders above elsewhere
        hv=np.full(V.shape,NA,np.uint16)
        for v,(hid,_) in TO_HOMBA.items(): hv[o==v]=HV[hid]
        hv[np.isin(o,(1045,1048,1055,1091,1199))]=NA; hv[hb>0]=NA
        for v in HOMBAV:
            t_=HGROUP[v]
            if good and keep(t_): hv[(hb==v)&(sh>=STEADY)]=HOUT[v]
        for v in np.unique(hv[m]):
            if v==NA: continue
            l,n=ndi.label((hv==v)&m); a=np.bincount(l.ravel()); bad=a*(F*row.pixel_um/1e3)**2<MIN_AREA; bad[0]=False; hv[bad[l]]=NA
        B[s]=np.where(m,hv,B[s]); side[s]=np.where(m,np.where(pC[0]>0,2,1),side[s])
        cp=ndi.binary_dilation(np.pad((inp&(A!=NA))[::ST,::ST],((0,X.shape[0]-inp[::ST,::ST].shape[0]),(0,X.shape[1]-inp[::ST,::ST].shape[1])))>0,iterations=1); PT[:,cp]=np.where(np.isin(ndi.map_coordinates(np.pad(A,((0,ST*2),(0,ST*2)))[::ST,::ST][:X.shape[0],:X.shape[1]].astype(float),np.stack(np.meshgrid(*[np.arange(n) for n in X.shape],indexing='ij')),order=0),DEEPV),ptD,ptC)[:,cp]
        info.append(dict(piece={'W':'whole','L':'left','R':'right','H':'hindbrain'}[r.piece],cutting_level=lev,depth_mm=round(float(r.w),2),depth_sd_mm=round(float(r.w_sd),2),outline_dice=round(float(qc.outline_dice),3),gray_white_agreement=None if np.isnan(agree) else round(agree,3),names_allowed=bool(good),damaged=src in DAMAGED))
    return slide,dict(A=A,B=B,side=side,full=full,PT=PT,info=info,px=float(row.pixel_um) if row.pixel_um==row.pixel_um else .438748,shape=(H,W),tissue=int(tis.sum()))
def store(path,arr,px,lab,colors,props,note):
    if os.path.exists(path): shutil.rmtree(path)
    g=zarr.open_group(path,mode='w',zarr_format=3); g.attrs['ome']=dict(version='0.5'); l=g.create_group('labels'); l.attrs['ome']=dict(version='0.5',labels=list(arr))
    for n,a in arr.items():
        h=l.create_group(n); ds=[]; b=a; f=F; k=0
        while True:
            sh=tuple(int(np.ceil(x/512)*512) for x in b.shape); z=h.create_array(str(k),shape=b.shape,chunks=(512,512),shards=sh,dtype=b.dtype,compressors=zarr.codecs.BloscCodec(cname='zstd',clevel=5,shuffle='bitshuffle'),dimension_names=('y','x')); z[:]=b; ds.append(dict(path=str(k),coordinateTransformations=[dict(type='scale',scale=[f*px]*2),dict(type='translation',translation=[(f-1)/2*px]*2)]))
            if max(b.shape)<=512: break
            b=b[::2,::2]; f*=2; k+=1
        # nearest-pixel pyramid: level k keeps pixel (0,0) of each block, so its position is that of the first pixel
        for i,d in enumerate(ds): d['coordinateTransformations'][1]['translation']=[(F-1)/2*px]*2
        u=[int(x) for x in np.unique(a) if x]; c,p=(colors,props) if n=='regions' else ({1:'#508cff',2:'#ff963c'},{1:'left',2:'right'}); h.attrs['ome']=dict(version='0.5',multiscales=[dict(name=n,axes=[dict(name=x,type='space',unit='micrometer') for x in 'yx'],datasets=ds,type='nearest')],**{'image-label':dict(version='0.5',colors=[{'label-value':i,'rgba':[int(c[i][j:j+2],16) for j in(1,3,5)]+[255]} for i in u],properties=[{'label-value':i,'name':p[i]} for i in u])})
if __name__=='__main__':
    import publish_write as PW
    ps=[p for p in IM.index if len(sys.argv)<3 or re.search(sys.argv[2],p)]; t=time.time(); r=Parallel(int(sys.argv[1]))(delayed(PW.write)(p) for p in ps); PW.finish([x for x in r if x[1]],[p for p,x in r if not x],trial=len(sys.argv)>2); print('min',round((time.time()-t)/60,1))
