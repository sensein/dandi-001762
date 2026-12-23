"""One volume of this brain per stain from its own sections (block frame: u right, v superior, w depth), 0.25 mm. Every piece enters with its own in-plane affine and depth; between sections linear in depth."""
import numpy as np,pandas as pd,cv2
from scipy import ndimage as ndi
from levels import region
import pose as Q
S=.25; U=np.arange(-34,34,S); V=np.arange(-30,30,S); W=np.arange(-34,24,S); P=Q.P
def main(tag='aff',name='vol'):
    d=pd.read_csv('../out/pose/place.tsv',sep='\t'); d=d[d.placed&~((d.image=='mr243Nissl_c09_s46a'))]
    a=pd.read_csv('../out/pose/affine.tsv',sep='\t'); d=d.merge(a[['image','piece','rot','tu','tv','lu','lv','sh']],on=['image','piece'])
    # scale and shear follow a smooth curve over the levels of the same kind of piece: single sections do not get their own shape
    d['kind']=d.series+'_'+[region(*t) for t in zip(d.series,d.section,d.piece)]
    for k,g in d.groupby('kind'):
        for c in('lu','lv','sh'):
            K=np.exp(-(g.L.values[:,None]-g.L.values)**2/2/4.**2); r=g[c].values; md=np.median(r); w=1/(1+((r-md)/.04)**2); d.loc[g.index,c+'s']=(K*w)@r/(K@w)
    out={}
    for se in 'FN':
        q=d[d.series==se]; vol={}; 
        for part in('cerL','cerR','hind'):
            sl={}
            for r in (q[q.piece=='H'] if part=='hind' else q[q.piece.isin(['W',part[3]])]).itertuples():
                z=np.load(f'../out/pieces/{r.image}_{r.piece}.npz'); g=z['g'].astype(np.float32)/255; cy,cx=ndi.center_of_mass(z['m']); c,s=np.cos(r.rot),np.sin(r.rot); A=np.array([[c*np.exp(r.lus),(c*r.shs-s)*np.exp(r.lvs)],[s*np.exp(r.lus),(s*r.shs+c)*np.exp(r.lvs)]]); Af=np.c_[A,[r.tu,r.tv]]
                if tag=='aff': np.save(f'../out/v2/aff_{r.image}_{r.piece}.npy',Af)
                else: Af=np.load(f'../out/v2/{tag}_{r.image}_{r.piece}.npy')
                I=np.linalg.inv(Af[:,:2]); uu,vv=np.meshgrid(U-Af[0,2],V-Af[1,2]); x=I[0,0]*uu+I[0,1]*vv; y=I[1,0]*uu+I[1,1]*vv
                im=cv2.remap(cv2.GaussianBlur(g,(0,0),1.6),(cx+x/P).astype(np.float32),(cy-y/P).astype(np.float32),1,borderValue=0); k=round(r.w,3); im=im if r.piece!='W' else np.where(U<0 if part=='cerL' else U>=0,im,0); sl[k]=np.maximum(sl.get(k,0),im); pass
            ks=np.array(sorted(sl)); st=np.stack([sl[k] for k in ks]); o=np.zeros((len(W),len(V),len(U)),np.float32)
            for i,w in enumerate(W):
                if w<ks[0]-.5 or w>ks[-1]+.5: continue
                j=np.clip(np.searchsorted(ks,w)-1,0,len(ks)-2); f=np.clip((w-ks[j])/(ks[j+1]-ks[j]),0,1); o[i]=(1-f)*st[j]+f*st[j+1]
            vol[part]=o; out[se+'_ks_'+part]=ks
        out[se]=np.maximum(np.maximum(vol['cerL'],vol['cerR']),vol['hind']); out[se+'_ks_cer']=np.union1d(out[se+'_ks_cerL'],out[se+'_ks_cerR'])
    np.savez_compressed(f'../out/v2/{name}.npz',**out); d.to_csv('../out/v2/pieces.tsv',sep='\t',index=False)
    M=[]
    for se in 'FN':
        v=out[se]; M.append(np.hstack([v[::-1][:, ::-1][:, :, 136-20].T[::-1] if False else v[:,:,116].T[::-1],v[:,:,96].T[::-1]])); M.append(np.hstack([v[:,130].T if False else v[:,140].T,v[:,170].T]))
    m=max(x.shape[1] for x in M); cv2.imwrite(f'../out/look/{name}.png',np.vstack([np.pad(x,((0,3),(0,m-x.shape[1])))*255 for x in M]))
if __name__=='__main__':
    import sys; main(*sys.argv[1:])
