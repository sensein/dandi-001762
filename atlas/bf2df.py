"""Bright field -> dark field, same physical section: affine (MI) on 56 um images; writes transform (mm, both images' own pixel-center frame), DF mask from BF mask, residual by a second, independent start."""
import ants,cv2,numpy as np,re,glob,json,os
from joblib import Parallel,delayed
P=.056160; O='../out/bf2df/'; os.makedirs(O,exist_ok=True)
rd=lambda f:cv2.imread(f)
def im(a): return ants.from_numpy(a.astype(np.float32),spacing=(P,P))
def run(n):
    d=rd(f'../reduced/r128/mr243FS_c19_s{n:02d}nDF.png').max(2).astype(np.float32); D=im(np.log(np.minimum(d,np.percentile(d,99.5))+3))
    pcs=['n'] if n!=13 else ['a','b']; out=np.zeros(d.shape,np.uint8); res=[]
    for p in pcs:
        b=rd(f'../reduced/r128/mr243FS_c19_s{n:02d}{p}.png'); m=cv2.imread(f'../reduced/mask/mr243FS_c19_s{n:02d}{p}.png',0)>0
        g=b.astype(np.float32).mean(2); g[~m]=230; B=im(g)
        # start: footprints (scan rectangles) share their top-left within ~1 mm; piece b sits at the right
        off=(0,0) if p!='b' else (0,-(d.shape[1]-b.shape[1])*P)
        best=None
        for k,(dx,dy) in enumerate([(0,0),(.4,.4),(-.4,.2)]):
            t0=ants.create_ants_transform('AffineTransform',dimension=2,matrix=np.eye(2),translation=(off[0]+dy,off[1]+dx)); ants.write_transform(t0,f'/dev/shm/i{n}{p}{k}.mat')
            r=ants.registration(D,B,'Affine',initial_transform=f'/dev/shm/i{n}{p}{k}.mat',aff_metric='mattes',aff_iterations=(400,300,200,60),aff_shrink_factors=(6,4,2,1),aff_smoothing_sigmas=(3,2,1,0),random_seed=1)
            w=r['warpedmovout']; v=ants.image_mutual_information(D,w)
            q=ants.read_transform(r['fwdtransforms'][0]); 
            res.append((p,k,v,q)); 
            if best is None or v<best[0]: best=(v,r['fwdtransforms'],q)
        M=ants.apply_transforms(D,im(m*1.),best[1],interpolator='nearestNeighbor').numpy()>.5; out|=M.astype(np.uint8)*255
        ants.write_transform(best[2],O+f's{n:02d}{p}_from-BF_to-DF.mat')
        c=np.array([[a,b_] for a in(5,d.shape[0]*P-5) for b_ in(5,d.shape[1]*P-5)]); sp=np.max([np.linalg.norm(np.array([np.array(r_[3].apply_to_point(x))-np.array(best[2].apply_to_point(x)) for x in c.tolist()]),axis=1).max() for r_ in res if r_[0]==p])
        res[-1]=res[-1]+(sp,best[0],np.asarray(best[2].parameters).round(4).tolist())
    cv2.imwrite(f'../reduced/mask/mr243FS_c19_s{n:02d}nDF.png',out)
    return [(n,)+(x[0],)+x[4:] for x in res if len(x)>4]
ns=[int(re.search(r'_s(\d+)nDF',f)[1]) for f in sorted(glob.glob('../reduced/r128/*nDF.png'))]
ns=[n for n in ns if n not in(23,)]  # BF of 23 is a second scan of 24
r=sum(Parallel(16)(delayed(run)(n) for n in ns),[])
for x in r: print(*x)
