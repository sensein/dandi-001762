"""GPU version of the exhaustive search (same cost as pose.py)."""
import torch,numpy as np,sys,time,torch.nn.functional as F
import pose as Q
D='cuda'
def oblique_t(vol,aff,p,y,W):
    R=torch.tensor(Q.rot(p,y),dtype=torch.float32,device=D); w,v,u=torch.meshgrid(*[torch.tensor(x,dtype=torch.float32,device=D) for x in(W,Q.V,Q.U)],indexing='ij')
    X=torch.stack([u,-w,v],-1)@R.T+torch.tensor(Q.C0,dtype=torch.float32,device=D); i=(X-torch.tensor(aff[:3,3],dtype=torch.float32,device=D))/torch.tensor(np.diag(aff)[:3],dtype=torch.float32,device=D)
    s=torch.tensor(vol.shape,device=D)-1; g=(2*i/s-1)[...,[2,1,0]]; return F.grid_sample(vol[None,None],g[None],align_corners=True)[0,0]
def fit(fix,mov,x0,its=((2.,40),(1.,40),(0,25)),lim=.18):
    x=x0.clone().requires_grad_(True); sc=torch.tensor([.1,2,2,.08,.08,.05],device=D); hu,hv=Q.U[-1],Q.V[-1]
    gu,gv=torch.meshgrid(torch.tensor(Q.U,dtype=torch.float32,device=D),torch.tensor(Q.V,dtype=torch.float32,device=D),indexing='xy')
    def warp(x,m):
        y=x*sc; c,s=torch.cos(y[:,0]),torch.sin(y[:,0]); lu,lv=torch.exp(y[:,3]),torch.exp(y[:,4]); a,b,e,d=c*lu,(c*y[:,5]-s)*lv,s*lu,(s*y[:,5]+c)*lv
        n=(...,None,None); X=a[n]*gu+b[n]*gv+y[:,1][n]; Y=e[n]*gu+d[n]*gv+y[:,2][n]; return F.grid_sample(m,torch.stack([X/hu,Y/hv],-1),align_corners=True)
    for s,n in its:
        f,m=Q.blur(fix,s),Q.blur(mov,s); o=torch.optim.Adam([x],lr=.12 if s>0 else .05,betas=(.85,.98))
        for _ in range(n):
            o.zero_grad(); y=x*sc; pen=75*((y[:,3:5].abs()-lim).clamp(min=0)**2).sum(1)+2*(y[:,3]-y[:,4])**2+2*y[:,5]**2+.15*y[:,0]**2
            (-(Q.sim(f,warp(x,m),None)-pen).sum()).backward(); o.step()
    with torch.no_grad(): w=warp(x,mov); return Q.sim(fix,w,None),(x*sc).detach(),w
def blurdev():
    b=Q.blur
    def g(x,s):
        if s<=0: return x
        r=int(3*s+.5); k=torch.exp(-torch.arange(-r,r+1,dtype=x.dtype,device=x.device)**2/2/s**2); k/=k.sum(); return F.conv2d(F.conv2d(x,k.view(1,1,-1,1),padding=(r,0)),k.view(1,1,1,-1),padding=(0,r))
    Q.blur=g
blurdev()
class Search:
    def __init__(s,sel=None):
        g,r,s.aff=Q.volumes(); s.d=Q.pieces(); 
        if sel is not None: s.d=s.d[sel(s.d)].reset_index(drop=True)
        r=r.astype(np.int16).copy(); c_=np.asanyarray(Q.L('../out/template/cerebellum.nii.gz').dataobj)>0; bs=(r==3)&~c_; r=torch.tensor(r,device=D); c_=torch.tensor(c_,device=D); bs=torch.tensor(bs,device=D); from levels import region; s.reg=[region(q.series,q.section,q.piece) for q in s.d.itertuples()]; s.vol={(a,k):torch.where(r==c,torch.tensor(g[a],device=D),0.) if k!='W' else torch.tensor(g[a],device=D) for a in 'FN' for k,c in dict(W=0,L=1,R=2,H=3).items()}; s.vol.update({(a,k):torch.where(q,torch.tensor(g[a],device=D),0.) for a in 'FN' for k,q in dict(B=bs,C=c_).items()})
        pc=[Q.piece(q.image,q.piece) for q in s.d.itertuples()]; s.f=torch.tensor(np.stack([a for a,_,_ in pc]),dtype=torch.float32,device=D)[:,None]; s.c=np.array([c for _,c,_ in pc]); s.ar=torch.tensor([a for _,_,a in pc],device=D,dtype=torch.float32)
    def run(s,p,y,W,near=None,bs=1536,x0=None):
        """near: (n,) expected depth and half width -> only those depths"""
        n=len(s.d); S=np.full((n,len(W)),np.nan,np.float32); X=np.zeros((n,len(W),6),np.float32); ob={}; jobs=[]
        U=torch.tensor(Q.U,dtype=torch.float32,device=D); V=torch.tensor(Q.V,dtype=torch.float32,device=D); I=[];K=[];M=[];Z=[]
        for i,q in enumerate(s.d.itertuples()):
            k=(q.series,s.reg[i])
            if k not in ob:
                o=oblique_t(s.vol[k],s.aff,p,y,W); m=(o>.12).float(); a=m.sum((1,2)); ob[k]=(o,a*Q.ST**2,(m.sum(1)@U)/a.clamp(min=1),(m.sum(2)@V)/a.clamp(min=1))
            o,a,cu,cv=ob[k]; ok=(a>.35*s.ar[i])&(a<2.8*s.ar[i])
            if near is not None: ok&=torch.tensor(np.abs(W-near[0][i])<=near[1],device=D)
            j=ok.nonzero()[:,0]; 
            if len(j)==0: continue
            z=torch.zeros(len(j),6,device=D); z[:,1]=cu[j]/2; z[:,2]=cv[j]/2; z[:,3]=z[:,4]=(.5*torch.log(a[j]/s.ar[i])).clamp(-.15,.15)/.08
            I+= [i]*len(j); K+=j.tolist(); M.append((k,j)); Z.append(z)
        I=np.array(I);K=np.array(K);Z=torch.cat(Z); M=[(k,x) for k,j in M for x in j.tolist()]
        for a in range(0,len(I),bs):
            e=slice(a,a+bs); mv=torch.stack([ob[k][0][x] for k,x in M[e]])[:,None]; sc,x,_=fit(s.f[I[e]],mv,Z[e]); S[I[e],K[e]]=sc.cpu().numpy(); X[I[e],K[e]]=x.cpu().numpy()
        return S,X
if __name__=='__main__':
    ang=[tuple(map(float,a.split(','))) for a in sys.argv[3:]]; W=np.arange(-36,40+1e-6,float(sys.argv[2])); s=Search(); t=time.time(); A=[];B=[]
    for p,y in ang: a,b=s.run(p,y,W); A.append(a);B.append(b); print(p,y,round(float(np.nanmean(np.nanmax(a,1))),4),round(time.time()-t),flush=True)
    np.savez_compressed(sys.argv[1],S=np.array(A),X=np.array(B),ang=np.array(ang),W=W); s.d.to_csv(sys.argv[1]+'.tsv',sep='\t',index=False)
