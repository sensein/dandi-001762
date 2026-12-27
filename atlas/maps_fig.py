"""Pictures of the new maps: section image, CHARM 6 + SARM 6, D99 v2, HOMBA, certainty; 28 um pixels. maps_fig.py FIG [set=ARM,D99,..] IMAGE..."""
import sys,os,json,cv2,numpy as np,pandas as pd
from scipy import ndimage as ndi
from maps import O,WM,NA
import zarr
FIG,STORE,IMS=sys.argv[1],sys.argv[2],sys.argv[3:]; FT=cv2.FONT_HERSHEY_DUPLEX; os.makedirs(FIG,exist_ok=True); RT={a:pd.read_csv(O+f'seg-{a}_dseg.tsv',sep='\t').set_index('index') for a in('ARM','D99','HOMBA')}
def box(a,s,x,y,z=.45,c=(255,255,255)):
    (w,h),_=cv2.getTextSize(s,FT,z,1); x=int(np.clip(x,2,a.shape[1]-w-4)); cv2.rectangle(a,(x-3,y-h-4),(x+w+3,y+4),(30,30,30),-1); cv2.putText(a,s,(x,y),FT,z,c,1,cv2.LINE_AA)
def bar(a,um): L=int(round(5000/um)); h=a.shape[0]; cv2.rectangle(a,(8,h-46),(L+22,h-8),(30,30,30),-1); cv2.rectangle(a,(14,h-20),(14+L,h-14),(255,255,255),-1); cv2.putText(a,'5 mm',(14,h-26),FT,.55,(255,255,255),1,cv2.LINE_AA)
hexc=lambda c:np.array([int(c[j:j+2],16) for j in(5,3,1)],np.float32)
def base(img):
    a=cv2.imread(f'../reduced/r64/{img}.png'); return np.clip(a.astype(np.float32)*min(6,200/max(np.percentile(a.max(2),99),1)),0,255) if 'DF' in img else a.astype(np.float32)
for img in IMS:
    z=np.load(O+img+'.npz'); info=json.loads(str(z['info'])); um=64*info['px_um']; I=base(img); st='FS DF' if 'DF' in img else 'nissl' if 'Nissl' in img else 'FS BF'; n=img.split('_s')[-1].replace('DF','').replace('n',''); P=[]
    a=I.astype(np.uint8).copy(); box(a,f'{st} {n}, {um:.0f} um pixels',10,24,.7); bar(a,um); P.append(a)
    gr=cv2.cvtColor(I.astype(np.uint8),cv2.COLOR_BGR2GRAY)[...,None].repeat(3,2).astype(np.float32); gr=gr if 'DF' not in img else np.clip(gr*1.3,0,255)
    for s,t in (('ARM','CHARM 6 + SARM 6 (NMT 2.1)'),('D99','D99 v2'),('HOMBA','HOMBA basal ganglia (Mac25)')):
        v=z[s][::2,::2].astype(int); v=np.pad(v,((0,max(0,I.shape[0]-v.shape[0])),(0,max(0,I.shape[1]-v.shape[1]))))[:I.shape[0],:I.shape[1]]; u=[i for i in np.unique(v) if i>0]; lut=np.zeros((10000,3),np.float32); al=np.zeros(10000,np.float32)
        for i in u: lut[i]=hexc(RT[s].color[i]); al[i]=.12 if i==WM else 0 if (i==NA and s=='HOMBA') else .5
        o=gr*(1-al[v][...,None])+lut[v]*al[v][...,None]; e=(v!=np.roll(v,1,0))|(v!=np.roll(v,1,1)); o[e&(v>0)]=o[e&(v>0)]*.3; o=o.astype(np.uint8).copy(); used=[]
        for i in sorted((i for i in u if i<WM),key=lambda i:-(v==i).sum()):
            l,_=ndi.label(v==i); k=np.bincount(l.ravel())[1:]; m=l==k.argmax()+1
            if k.max()*(um/1e3)**2<.6: continue
            d=ndi.distance_transform_edt(m); y,x=np.unravel_index(d.argmax(),d.shape); nm=str(RT[s].abbreviation[i]).replace('CL_','').replace('CR_','').replace('SL_','').replace('SR_',''); nm=nm.replace('area_','')
            if any(abs(y-b)<15 and abs(x-c)<9*max(len(nm),q) for b,c,q in used): continue
            used.append((y,x,len(nm))); box(o,nm,x-4*len(nm),y+5,.42)
        nr=len({(i-500 if s=='ARM' and i%1000>=500 else i) for i in u if i<WM}); box(o,f'{t}: {nr} regions',10,24,.7); bar(o,um); P.append(o)
    for s in ('ARM','D99'):
        g=[x for x in json.load(open(f'{STORE}/zarr.json'))['attributes']['allineate']['samples'] if json.load(open(f"{STORE}/{x['path']}/zarr.json"))['attributes']['allineate']['image']==img][0]['path']; at=json.load(open(f'{STORE}/{g}/labels/certainty-{s}/zarr.json'))['attributes']['ome']['image-label']; v=zarr.open_array(f'{STORE}/{g}/labels/certainty-{s}/0',mode='r')[:][::2,::2].astype(int); v=np.pad(v,((0,max(0,I.shape[0]-v.shape[0])),(0,max(0,I.shape[1]-v.shape[1]))))[:I.shape[0],:I.shape[1]]; o=gr.copy()
        for c in at['colors']: m=v==c['label-value']; o[m]=o[m]*.4+np.array(c['rgba'][2::-1])*.6
        o=o.astype(np.uint8).copy(); box(o,f'certainty of {s}',10,24,.7); bar(o,um)
        T={1:'tested here',2:'tested within 3 levels',3:'not tested',4:'near a border (within its error)',5:'near a border between cortical areas: atlas only',6:'white matter',7:'not assigned',8:'image and atlas disagree on gray or white matter',9:'order in question: names may be off'}
        for k,c in enumerate(at['colors']): y=50+20*k; cv2.rectangle(o,(8,y-12),(24,y+4),tuple(int(q) for q in c['rgba'][2::-1]),-1); box(o,T[c['label-value']],32,y+2,.45)
        P.append(o)
    w=[np.vstack([P[0],P[3]]),np.vstack([P[1],P[2]]),np.vstack([P[4],P[5]])]; f=f'{FIG}/maps_{st.replace(" ","")}{n}.jpg'; cv2.imwrite(f,np.hstack(w),[cv2.IMWRITE_JPEG_QUALITY,92]); print(f,np.hstack(w).shape)
