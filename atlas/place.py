"""Depth of every section: smooth curve over the cutting level (line + GP), all pieces together, per part. Leave-one-section-out gives the position error; the order is not forced."""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from levels import level
def load(p):
    z=np.load(f'../out/pose/fine{p}.npz'); d=pd.read_csv(f'../out/pose/fine{p}.npz.tsv',sep='\t'); d['L']=[level(a,b,c) for a,b,c in zip(d.series,d.section,d.piece)]; return z['S'],z['X'],z['ang'],z['W'],d
def peaks(S,W):
    s=np.nan_to_num(S,nan=-1); k=np.clip(s.argmax(1),2,len(W)-3); w=np.zeros(len(k)); c=w.copy(); v=s.max(1)
    for i,j in enumerate(k):
        a=np.polyfit(W[j-2:j+3]-W[j],s[i,j-2:j+3],2); w[i]=W[j]+(np.clip(-a[1]/2/a[0],-.5,.5) if a[0]<0 else 0); c[i]=v[i]
    # width: depth range within .02 of the peak
    wd=np.array([np.ptp(W[(s[i]>v[i]-.02)&(np.abs(W-w[i])<4)]) if v[i]>0 else 9 for i in range(len(k))]); return w,v,wd
def gp(L,y,sd,Lq,ls=9.,sg=.7,off=None):
    H=np.stack([np.ones_like(L),L],1); K=sg**2*np.exp(-(L[:,None]-L)**2/2/ls**2)+np.diag(sd**2); Hq=np.stack([np.ones_like(Lq),Lq],1); Kq=sg**2*np.exp(-(Lq[:,None]-L)**2/2/ls**2)
    Ki=np.linalg.inv(K); A=np.linalg.inv(H.T@Ki@H); b=A@H.T@Ki@y; m=Hq@b+Kq@Ki@(y-H@b); R=Hq-Kq@Ki@H; v=sg**2-np.einsum('ij,jk,ik->i',Kq,Ki,Kq)+np.einsum('ij,jk,ik->i',R,A,R); return m,np.sqrt(np.maximum(v,0)),b
def robust(L,y,sd,Lq,**k):
    s=sd.copy()
    for _ in range(6): m,_,_=gp(L,y,s,L,**k); r=(y-m)/sd; s=sd*np.sqrt(np.maximum(1,np.abs(r)/1.5))
    return gp(L,y,s,Lq,**k)
if __name__=='__main__':
    fig,ax=plt.subplots(2,2,figsize=(18,11)); out=[]
    for r,p in enumerate('CH'):
        S,X,ang,W,d=load(p); ok_=np.isfinite(S).any(2).all(0); m=np.array([np.nanmax(np.nan_to_num(s,nan=-1),1)[ok_].mean() for s in S]); print(p,'angles',{tuple(a):round(float(v),4) for a,v in zip(ang,m)}); 
        best=int(m.argmax()) if p=='C' else int(np.flatnonzero((ang[:,0]==20)&(ang[:,1]==-1.5))[0]); y,v,wd=peaks(S[best],W); nmed=((d.series=='F')&d.section.between(68,72)|(d.series=='N')&d.section.between(72,74)).values; med=(nmed|((d.series=='F')&(d.section==57)).values) if p=='H' else np.zeros(len(d),bool)
        nis=(d.series=='N').values; bad=(nis&(d.section==46).values&(d.piece=='R').values)|med
        # offset of the Nissl series in levels: profile likelihood
        L=d.L.values.astype(float); sd=np.clip(wd/4,.25,2); g=~bad
        o=np.arange(-1.2,.8,.05); q=[]
        for a in o: l=L+a*nis; mm,_,b=robust(l[g],y[g],sd[g],l[g]); q.append(np.abs(y[g]-mm).mean())
        a=o[int(np.argmin(q))] if p=='C' else A0; A0=a; l=L+a*nis; mm,se,b=robust(l[g],y[g],sd[g],l)
        res=y-mm; print(p,'best angle',ang[best],'Nissl offset (levels)',round(a,2),'mm per level',round(b[1],3),'residual median abs',round(np.median(np.abs(res[g])),2),'90%',round(np.percentile(np.abs(res[g]),90),2))
        # leave one level out (all pieces of both series on that level)
        lo=np.full(len(d),np.nan)
        for k in np.unique(L): t=(L==k)&g; e=g&(L!=k); 
        for k in np.unique(L):
            t=(L==k)&g; e=g&(L!=k)
            if t.any(): lo[t]=y[t]-robust(l[e],y[e],sd[e],l[t])[0]
        print('  leave one level out: median abs',round(np.nanmedian(np.abs(lo)),2),'90%',round(np.nanpercentile(np.abs(lo),90),2))
        rl=np.array([np.sqrt(np.nanmean(np.clip(lo[np.abs(L-k)<=4],-2,2)**2)) for k in L]); d['w_sd']=np.sqrt(se**2+rl**2).round(2); d['loo']=lo.round(2); d['placed']=~nmed if p=='H' else True; free=y.copy(); d['w_free']=free.round(2); d['score']=v.round(3); d['width']=wd; d['w']=mm.round(3); d['w_se']=se.round(3); d['resid']=res.round(2); d['used']=g; d['pitch'],d['yaw']=ang[best]; d['l']=l; out.append(d)
        for k,c in dict(W='k',L='tab:blue',R='tab:orange',H='g').items():
            for n,mk in ((0,'o'),(1,'^')):
                t=(d.piece==k).values&(nis==n); ax[r,0].scatter(l[t],y[t],c=c,marker=mk,s=22,label=f'{k} {"Nissl" if n else "tracer"}' if t.any() else None); ax[r,1].scatter(l[t],res[t],c=c,marker=mk,s=22)
                for i in np.flatnonzero(t&((np.abs(res)>.9)|bad)): ax[r,1].annotate(f'{d.series[i]}{d.section[i]}{k}',(l[i],np.clip(res[i],-4,4)),fontsize=7)
        s_=np.argsort(l); ax[r,0].plot(l[s_],mm[s_],'r-',lw=1); ax[r,1].axhline(0,c='r'); ax[r,1].set_ylim(-4,4); ax[r,0].legend(fontsize=7); ax[r,0].set_title(f'{"cerebrum" if p=="C" else "hindbrain"}: best depth, own fit'); ax[r,1].set_title('minus the common curve (mm)'); ax[r,0].invert_yaxis()
        for t in ax[r]: t.grid(alpha=.4); t.set_xlabel('cutting level')
    plt.tight_layout(); plt.savefig('../out/look/place.png',dpi=65); pd.concat(out).to_csv('../out/pose/place.tsv',sep='\t',index=False)
