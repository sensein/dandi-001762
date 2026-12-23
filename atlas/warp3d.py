"""3-D warp on a GPU (greedy diffeomorphic, local correlation of both stains + outline). warp3d.py linc|mac volume tag [fluid mm] [elastic mm]
Fixed = this brain in its block frame, moving = template cut by the same plane. Result: displacement fixed -> template block coordinates (w,v,u), mm."""
import torch,numpy as np,sys,time,torch.nn.functional as F
import pose as Q, vol3d as V3
from scipy import ndimage as ndi
D='cuda'; S=V3.S; O='../out/v2/'
def smooth(x,s):
    """x (1,C,w,v,u), s in voxels"""
    if s<.2: return x
    r=int(3*s+.5); k=torch.exp(-torch.arange(-r,r+1,device=D,dtype=torch.float32)**2/2/s**2); k/=k.sum(); C=x.shape[1]
    for a in range(3): sh=[1,1,1,1,1]; sh[2+a]=2*r+1; p=[0]*6; p[2*(2-a)]=p[2*(2-a)+1]=r; x=F.conv3d(F.pad(x,p,mode='replicate'),k.view(sh).expand(C,1,*sh[2:]),groups=C)
    return x
def grid(sh): return torch.stack(torch.meshgrid(*[torch.arange(n,device=D,dtype=torch.float32) for n in sh],indexing='ij'),0)[None]
def samp(x,p,mode='bilinear',pad='border'):
    n=torch.tensor(x.shape[2:],device=D,dtype=torch.float32).view(1,3,1,1,1)-1; return F.grid_sample(x,(2*p/n-1)[:, [2,1,0]].permute(0,2,3,4,1),mode=mode,padding_mode=pad,align_corners=True)
def lncc(a,b,m,r):
    k=2*r+1; av=lambda x:F.avg_pool3d(F.pad(x,(r,)*6),k,1); w=av(m)+1e-4; ma,mb=av(a*m)/w,av(b*m)/w; va=av(a*a*m)/w-ma**2; vb=av(b*b*m)/w-mb**2; c=av(a*b*m)/w-ma*mb; return (c*c.abs()/((va+1e-3)*(vb+1e-3)))
def register(fix,mov,mask,fo,mo,init=None,fluid=1.2,elastic=.25,wts=None,outw=.6,sched=((4,120),(2,100),(1,60)),r=3,log=True):
    """fix, mov (1,C,...) channels; fo, mo outlines; init: 3x4 voxel affine or None"""
    d=None
    for f,n in sched:
        dn=lambda x:F.avg_pool3d(x,f) if f>1 else x; a,b,m,oa,ob=dn(fix),dn(mov),(dn(mask)>.5).float(),dn(fo),dn(mo); sh=a.shape[2:]; g=grid(sh); off=(f-1)/2
        base=g if init is None else ((torch.einsum('ij,njwvu->niwvu',init[:,:3],g*f+off)+init[:,3].view(1,3,1,1,1))-off)/f
        d=torch.zeros(1,3,*sh,device=D) if d is None else F.interpolate(d,size=sh,mode='trilinear',align_corners=False)*2
        sf,se=fluid/S/f,elastic/S/f; best=None; t0=time.time()
        for i in range(n):
            d.requires_grad_(True); p=(samp(base,g+d) if init is not None else g+d); w=samp(b,p,pad='zeros'); ow=samp(ob,p,pad='zeros'); L=lncc(a,w,m,r); W_=torch.ones(1,a.shape[1],1,1,1,device=D) if wts is None else torch.tensor(wts,device=D).view(1,-1,1,1,1)
            sim=(L*W_*m).sum()/(m.sum()*W_.sum()); out=((oa-ow)**2*m).sum()/m.sum(); loss=-sim+outw*out; gr,=torch.autograd.grad(loss,d); d=d.detach()
            u=-smooth(gr,sf); u=u/(u.norm(dim=1).max()+1e-12)*(.4 if i<n*.6 else .2); d=smooth(samp(d,g+u)+u,se)
        if log: print('level',f,'local correlation',round(float(sim),4),'outline',round(float(out),4),round(time.time()-t0),'s',flush=True)
    return d.detach(),(samp(base,g+d) if init is not None else g+d).detach()
def moving(which):
    if which=='linc': g,r,aff=Q.volumes(); s={k:(g[k],aff) for k in 'FN'}
    else: im=Q.L(O+'mac_G.nii.gz'); a=np.asanyarray(im.dataobj).astype(np.float32); s={'F':(a,im.affine),'N':(a,im.affine)}
    return np.stack([Q.oblique(v,af,21.,-1.5,V3.W,1,V3.U,V3.V) for v,af in s.values()])
def linear(fix,mov,mask):
    """12-parameter start for a template of another size, Adam on 1 mm voxels"""
    f=4; a,b,m=[F.avg_pool3d(x,f) for x in(fix,mov,mask)]; g=grid(a.shape[2:])*f+1.5; c=torch.tensor(fix.shape[2:],device=D).float()/2; P=torch.zeros(3,4,device=D,requires_grad=True); o=torch.optim.Adam([P],lr=.004)
    for i in range(300):
        A=torch.eye(3,device=D)+P[:,:3]; p=torch.einsum('ij,njwvu->niwvu',A,g-c.view(1,3,1,1,1))+(c+P[:,3]*200).view(1,3,1,1,1); w=samp(b,(p-1.5)/f,pad='zeros'); q=m>.5; x,y=a.mean(1,keepdim=True)[q],w.mean(1,keepdim=True)[q]; x=x-x.mean();y=y-y.mean(); l=-(x*y).sum()/torch.sqrt((x*x).sum()*(y*y).sum()); o.zero_grad(); l.backward(); o.step()
    A=(torch.eye(3,device=D)+P[:,:3]).detach(); print('linear start, correlation',round(-float(l),3),'scale',np.linalg.svd(A.cpu().numpy())[1].round(3)); return torch.cat([A,(c+P[:,3].detach()*200-A@c)[:,None]],1)
def jac(D_): J=np.stack([np.stack(np.gradient(D_[i],S),0) for i in range(3)],0)+np.eye(3)[:,:,None,None,None]; return J[0,0]*(J[1,1]*J[2,2]-J[1,2]*J[2,1])-J[0,1]*(J[1,0]*J[2,2]-J[1,2]*J[2,0])+J[0,2]*(J[1,0]*J[2,1]-J[1,1]*J[2,0])
if __name__=='__main__':
    which,vn,tag=sys.argv[1:4]; fl=float(sys.argv[4]) if len(sys.argv)>4 else 1.2; el=float(sys.argv[5]) if len(sys.argv)>5 else .25
    z=np.load(O+vn+'.npz'); V=np.stack([z['F'],z['N']]); M=moving(which).astype(np.float32); tis=ndi.binary_closing(V.max(0)>.12,iterations=2); mask=ndi.binary_dilation(tis,iterations=4)
    for k,h in(('cer',None),('hind',None)): pass
    mask[V3.W>max(z['F_ks_cer'].max(),z['N_ks_cer'].max(),z['F_ks_hind'].max())+.3]=0
    T=lambda x:torch.tensor(x,device=D,dtype=torch.float32); fix,mov=T(V)[None],T(M)[None]; m=T(mask)[None,None]; fo=smooth(T(tis)[None,None],2.); mo=smooth(T(M.max(0)>.12)[None,None],2.)
    init=linear(fix,mov,m) if which=='mac' else None; d,p=register(fix,mov,m,fo,mo,init,fl,el); full=((p-grid(V.shape[1:]))*S)[0].cpu().numpy(); det=jac(full); t=tis&mask; w=samp(mov,p,pad='zeros')[0].cpu().numpy(); cc=lambda x,y:np.corrcoef(x[t],y[t])[0,1].round(3)
    np.savez_compressed(O+f'warp_{tag}.npz',D=full.astype(np.float32),ang=np.array([21.,-1.5])); print(tag,'fluid',fl,'elastic',el,'| Jacobian min',det[t].min().round(2),'1 and 99 %',np.percentile(det[t],[1,99]).round(2),'folded',int((det[t]<=0).sum()),'| shift along the axis, median',np.median(np.abs(full[0][t])).round(2),'95 %',np.percentile(np.abs(full[0][t]),95).round(2),'| correlation tracer',cc(V[0],M[0]),'->',cc(V[0],w[0]),'Nissl',cc(V[1],M[1]),'->',cc(V[1],w[1]))
    import cv2; r=lambda v:np.hstack([v[int((q+34)/.25)][::-1] for q in(-22,-10,-1,6,12,16)]); cv2.imwrite(f'../out/look/warp_{tag}.png',(np.vstack([r(V.max(0)),r(w.mean(0)),r(M.mean(0))])*255).clip(0,255).astype(np.uint8))
