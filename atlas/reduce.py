"""Decode every slide at 1/64 (28.08 um) with OpenJPEG, save PNG; also 1/128 (56.16 um) by 2x2 mean. No slide is changed."""
import subprocess,sys,os,tempfile,pandas as pd,numpy as np,cv2
from joblib import Parallel,delayed
R=os.environ['STACK_DIR']; O=R+'/atlas/reduced'; OPJ=os.environ['OPENJPEG']     # folder with bin/opj_decompress and lib64
t=pd.read_csv(R+'/info/images.tsv',sep='\t'); os.makedirs(O+'/r64',exist_ok=True); os.makedirs(O+'/r128',exist_ok=True)
def one(p):
    b=os.path.basename(p)[:-4]; o=f'{O}/r64/{b}.png'; o2=f'{O}/r128/{b}.png'
    if os.path.exists(o2): return None
    with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
        f=d+'/x.ppm'; q=subprocess.run([OPJ+'/bin/opj_decompress','-r','6','-i',f'{R}/original/{p}','-o',f,'-threads','4'],capture_output=True,text=True,env={**os.environ,'LD_LIBRARY_PATH':OPJ+'/lib64'})
        if not os.path.exists(f): return p,(q.stdout+q.stderr)[-300:]
        a=cv2.imread(f)
    cv2.imwrite(o,a); h,w=a.shape[0]//2*2,a.shape[1]//2*2; H,W=(a.shape[0]+1)//2,(a.shape[1]+1)//2
    a=cv2.copyMakeBorder(a,0,2*H-a.shape[0],0,2*W-a.shape[1],cv2.BORDER_REPLICATE)
    cv2.imwrite(o2,a.reshape(H,2,W,2,3).astype(np.float32).mean((1,3)).round().astype(np.uint8))
r=[x for x in Parallel(int(sys.argv[1]))(delayed(one)(p) for p in t.path) if x]
print('failed',r); print(len(os.listdir(O+'/r128')))
