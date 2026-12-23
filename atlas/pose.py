"""Exhaustive pose search: for each cutting angle, every piece against every depth, 2-D affine each. Saves score[angle,piece,depth] and affines.
Block frame: u=right, v=superior, w=posterior along the cut axis, origin C0 in template RAS. T(u,v,w)=C0+R(pitch,yaw)@(u,-w,v)."""
import torch,numpy as np,pandas as pd,nibabel as nib,sys,cv2,time,itertools
import torch.nn.functional as F
from scipy import ndimage as ndi
torch.set_num_threads(1)
T='../templates/linc/dandi/template_res-250um_desc-'; C0=np.array([0.,10.,16.]); ST=.5; P=.05616
U=np.arange(-34,34+1e-6,ST); V=np.arange(-28,28+1e-6,ST)
L=lambda f:nib.as_closest_canonical(nib.load(f))
def rot(p,y):
    p,y=np.radians([p,y]); Rx=np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]]); Rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]]); return Rz@Rx
def volumes():
    im=L(T+'MSME_T2w.nii.gz'); t=np.asanyarray(im.dataobj).astype(np.float32); m=np.asanyarray(L(T+'brain_mask.nii.gz').dataobj)>0; r=np.asanyarray(L(T+'regions_dseg.nii.gz').dataobj)
    fa=np.asanyarray(L(T+'DTI_FA.nii.gz').dataobj).astype(np.float32); so=np.asanyarray(L(T+'SANDI_frac1.nii.gz').dataobj).astype(np.float32)
    def n(v): lo,hi=np.percentile(v[m],[3,97]); return np.clip((v-lo)/(hi-lo),0,1)
    g={'F':.5*n(t)+.5*(1-n(fa)),'N':.5*n(t)+.5*n(so)}
    return {k:np.where(m,.25+.75*n(v),0).astype(np.float32) for k,v in g.items()},r,im.affine
def oblique(vol,aff,p,y,W,order=1,u=U,v=V):
    R=rot(p,y); g=np.stack(np.meshgrid(W,v,u,indexing='ij'),0).reshape(3,-1); X=C0[:,None]+R@np.stack([g[2],-g[0],g[1]]); i=(X-aff[:3,3:])/np.diag(aff)[:3,None]
    return ndi.map_coordinates(vol,i,order=order,cval=0).reshape(len(W),len(v),len(u))
def blur(x,s):
    if s<=0: return x
    r=int(3*s+.5); k=torch.exp(-torch.arange(-r,r+1,dtype=x.dtype)**2/2/s**2); k/=k.sum(); return F.conv2d(F.conv2d(x,k.view(1,1,-1,1),padding=(r,0)),k.view(1,1,1,-1),padding=(0,r))
def piece(b,k):
    """piece resampled to ST, centered on its centroid; v up"""
    g=np.load(f'../out/pieces/{b}_{k}.npz')['g'].astype(np.float32)/255; m=g>0; cy,cx=ndi.center_of_mass(m); 
    gu,gv=np.meshgrid(U,V); g=cv2.GaussianBlur(g,(0,0),ST/P/2.5); a=cv2.remap(g,(cx+gu/P).astype(np.float32),(cy-gv/P).astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
    return a,(cx,cy),m.sum()*P*P
def sim(a,b,w):
    """a fixed section, b warped template slice, w weight: global NCC of the images with their outline + local NCC"""
    def ncc(a,b): a=a-a.mean((2,3),keepdim=True); b=b-b.mean((2,3),keepdim=True); return (a*b).sum((1,2,3))/torch.sqrt((a*a).sum((1,2,3))*(b*b).sum((1,2,3))+1e-6)
    k=9; av=lambda x:F.avg_pool2d(x,k,1,k//2,count_include_pad=False); ma,mb=av(a),av(b); va=av(a*a)-ma**2; vb=av(b*b)-mb**2; c=(av(a*b)-ma*mb)/torch.sqrt((va+2e-3)*(vb+2e-3)); ww=((a>.12)|(b>.12)).to(a.dtype)
    return .5*ncc(a,b)+.5*(c*ww).sum((1,2,3))/ww.sum((1,2,3)).clamp(min=1)
E_=None
def fit(fix,mov,x0,its=((2.,40),(1.,40),(0,25)),lim=.18):
    """fix (B,1,v,u) sections; mov (B,1,v,u) template slices. x: rot, tu, tv, logs_u, logs_v, shear. Template coords = A*section coords + t"""
    B=fix.shape[0]; x=x0.clone().requires_grad_(True); sc=torch.tensor([.1,2,2,.08,.08,.05],dtype=fix.dtype); hu,hv=U[-1],V[-1]
    gu,gv=torch.meshgrid(torch.tensor(U,dtype=fix.dtype),torch.tensor(V,dtype=fix.dtype),indexing='xy')
    def warp(x,m):
        y=x*sc; c,s=torch.cos(y[:,0]),torch.sin(y[:,0]); lu,lv=torch.exp(y[:,3]),torch.exp(y[:,4]); A=torch.stack([torch.stack([c*lu,(c*y[:,5]-s)*lv],1),torch.stack([s*lu,(s*y[:,5]+c)*lv],1)],1)
        X=A[:,0,0,None,None]*gu+A[:,0,1,None,None]*gv+y[:,1,None,None]; Y=A[:,1,0,None,None]*gu+A[:,1,1,None,None]*gv+y[:,2,None,None]
        return F.grid_sample(m,torch.stack([X/hu,Y/hv],-1),align_corners=True)
    for s,n in its:
        f,m=blur(fix,s),blur(mov,s); o=torch.optim.Adam([x],lr=.12 if s>0 else .05,betas=(.85,.98))
        for _ in range(n):
            o.zero_grad(); y=x*sc; pen=1.5*((y[:,3:5].abs()-lim).clamp(min=0)**2).sum(1)*50+2*(y[:,3]-y[:,4])**2+2*y[:,5]**2+.15*y[:,0]**2
            l=-(sim(f,warp(x,m),None)-pen).sum(); l.backward(); o.step()
    with torch.no_grad(): return sim(fix,warp(x,mov),None),(x*sc).detach(),warp(x,mov)
def pieces(): return pd.read_csv('../out/pieces.tsv',sep='\t')
def run(args):
    p,y,W=args; torch.set_num_threads(1); g,r,aff=G; d=pieces(); out=np.full((len(d),len(W)),np.nan,np.float32); X=np.zeros((len(d),len(W),6),np.float32)
    ob={}
    for se in 'FN':
        for k in 'WLRH': ob[se,k]=oblique(np.where(r=={'L':1,'R':2,'H':3}[k],g[se],0) if k!='W' else g[se],aff,p,y,W)
    for i,q in enumerate(d.itertuples()):
        a,_,ar=PC[i]; S=ob[q.series,q.piece]; m=S>.12; am=m.sum((1,2))*ST*ST; ok=np.flatnonzero((am>.35*ar)&(am<2.8*ar))
        if not len(ok): continue
        x0=np.zeros((len(ok),6),np.float32)
        for j,w in enumerate(ok): vv,uu=np.nonzero(m[w]); x0[j,1:3]=U[uu].mean()/2,V[vv].mean()/2; x0[j,3:5]=np.clip(.5*np.log(am[w]/ar),-.15,.15)/.08
        f=torch.tensor(a,dtype=torch.float32)[None,None].expand(len(ok),1,-1,-1); s,x,_=fit(f,torch.tensor(S[ok],dtype=torch.float32)[:,None],torch.tensor(x0)); out[i,ok]=s.numpy(); X[i,ok]=x.numpy()
    print(p,y,'mean max',np.nanmean(np.nanmax(out,1)),flush=True); return out,X
def init():
    global G,PC; G=volumes(); PC=[piece(q.image,q.piece) for q in pieces().itertuples()]
if __name__=='__main__':
    import multiprocessing as mp
    ang=[tuple(map(float,a.split(','))) for a in sys.argv[3:]]; st=float(sys.argv[2]); W=np.arange(-34,34+1e-6,st)
    # one task = angle x chunk of depths
    ch=[W[i::4] for i in range(4)]; tasks=[(p,y,c) for p,y in ang for c in ch]; init(); t=time.time()
    with mp.get_context('fork').Pool(int(__import__('os').environ.get('SLURM_CPUS_PER_TASK',8))) as po: R=po.map(run,tasks,chunksize=1)
    n=len(R[0][0]); S=np.full((len(ang),n,len(W)),np.nan,np.float32); X=np.zeros(S.shape+(6,),np.float32)
    for t_,(a,b) in enumerate(R): S[t_//4][:,t_%4::4]=a; X[t_//4][:,t_%4::4]=b
    np.savez_compressed(sys.argv[1],S=S,X=X,ang=np.array(ang),W=W); print('min',(time.time()-t)/60)
