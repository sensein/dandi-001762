"""Published maps against all outlines by eye: share of the published area of a structure that lies inside its outline (is what we say right?), and share of the outline that is covered."""
import json,zarr,numpy as np,pandas as pd,cv2,glob,os,sys
os.environ.setdefault('STACK_DIR',os.path.abspath('../..')); sys.path.insert(0,'../../bids'); import make_bids as MB
from publish_write import stem,CS
B=os.environ.get('ATLAS_OUT','../out/bids'); S={}
for f in('../out/marks/marks.json','../out/marks2/marks2.json','../out/marks2/marks3.json'): 
    for k,v in json.load(open(f))['sections'].items(): S.setdefault(k,[]).append((f[-11:-5],v['polygons']))
OLD={os.path.basename(p['old'])[:-4]:p['old'] for p in MB.plan()}; V=dict(caudate=([1045],[120]),putamen=([1048],[124]),pallidum=([1056,1057],[132,133]),GPi=([1057],[133]),STN=([1091],[198]),SN=([1199],[360]),thalamus=([1105,],[149]),LGN=([1151],[174]),hippocampus=([1012],[781]),amygdala=([1016],[97])); R=[]
for k,sets in S.items():
    f=f'{B}/sub-MR243/micr/{stem(OLD[k])}_seg-'
    if not os.path.exists(f+'HOMBA_dseg.ome.zarr'): continue
    wd=cv2.imread(f'../reduced/r128/{k}.png',0).shape[1]; px=.05616
    for j,seg in enumerate(('CHARMSARM','HOMBA')):
        a=zarr.open_group(f+seg+'_dseg.ome.zarr',mode='r')['labels/regions/0'][:]; sd=zarr.open_group(f+seg+'_dseg.ome.zarr',mode='r')['labels/side/0'][:]
        for sn,pl in sets:
            for n,p in pl.items():
                st,side=n.rsplit('_',1); q=np.array(p); x=(wd-1-(q[:,0]/px-.5))*128+32; y=(q[:,1]/px-.5)*128+32; m=np.zeros(a.shape,np.uint8); cv2.fillPoly(m,[np.round(np.c_[(x-15.5)/32,(y-15.5)/32]).astype(np.int32)],1); m=m>0; pub=np.isin(a,V[st][j]); 
                if side in 'LR' and len(side)==1: pub&=sd==(1 if side=='L' else 2)
                R.append((seg,st,sn,k[5:],side,pub.sum()*(32*.4388e-3)**2,(pub&m).sum()/max(1,pub.sum()) if pub.any() else np.nan,(pub&m).sum()/m.sum()))
d=pd.DataFrame(R,columns='seg structure set section side published_mm2 right covered'.split()); d.round(3).to_csv('../out/pubtest.tsv',sep='\t',index=False); g=d[d.published_mm2>0].groupby(['seg','structure']); print(g.agg(n=('right','size'),right=('right','median'),worst=('right','min'),covered=('covered','median')).round(2).to_string()); print(d[(d.right<.8)].round(2).to_string())
