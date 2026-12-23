"""All outlines (first and second set) under any mapping. eval2.py -> table by structure, section and method."""
import json,numpy as np,pandas as pd,cv2,sys,os
from scipy import ndimage as ndi
import labels as L1, labels2 as L2
SARM=dict(caudate=[45],putamen=[48],pallidum=[55],LGN=[151],STN=[91],SN=[199],thalamus=None,hippocampus=[12]); HO=dict(caudate=[121,122,123],putamen=[125,126,127,2446],pallidum=[132,133],STN=[198],SN=[360])
sets={'first':json.load(open('../out/marks/marks.json'))['sections'],'second':json.load(open('../out/marks2/marks2.json'))['sections']}; P=.05
def ev(fpt,flab,which=('first','second')):
    R=[]
    for se in which:
        for img,s in sets[se].items():
            for n,pl in s['polygons'].items():
                st,sd=n.rsplit('_',1); p=np.array(pl); x0,y0=p.min(0)-5; x1,y1=p.max(0)+5; X,Y=np.meshgrid(np.arange(x0,x1,P),np.arange(y0,y1,P)); m=np.zeros(X.shape,np.uint8); cv2.fillPoly(m,[np.round((p-[x0,y0])/P).astype(np.int32)],1); m=m>0; pt=fpt(img+'_W',X,Y); a=flab(st,pt)
                if a is None: continue
                if sd in('L','R'): a&=(pt[0]<0) if sd=='L' else (pt[0]>0)
                if a.sum()<10: R.append((se,img[5:].replace('_c19_s','').replace('_c09_s',''),st,sd,0.,np.nan)); continue
                e=lambda q:q&~ndi.binary_erosion(q); da,dm=ndi.distance_transform_edt(~e(a))*P,ndi.distance_transform_edt(~e(m))*P; R.append((se,img[5:].replace('_c19_s','').replace('_c09_s',''),st,sd,2*(a&m).sum()/(a.sum()+m.sum()),np.r_[da[e(m)],dm[e(a)]].mean()))
    return pd.DataFrame(R,columns='set section structure side dice border'.split())
def sarm(st,pt):
    if st=='thalamus': return L1.vote('SARM_2',pt)==105
    a=np.isin(L1.vote('SARM_5',pt),SARM[st]); return a
def homba(name): return lambda st,pt: np.isin(L2.vote(name,pt),HO[st]) if st in HO else None
def show(T):
    k=pd.concat([t.assign(m=n) for n,t in T.items()]); k['q']=k.structure+' '+k.section
    print('Dice, mean of both sides'); print(k.pivot_table(index=['set','q'],columns='m',values='dice',sort=False).round(2).to_string()); print('mean border distance, mm, by structure'); print(k.pivot_table(index=['set','structure'],columns='m',values='border',sort=False).round(2).to_string()); print('overall Dice',k.groupby(['set','m'],sort=False).dice.mean().round(3).to_dict())
def msarm(st,pt): return L2.vote('mac_SARM_2',pt)==105 if st=='thalamus' else np.isin(L2.vote('mac_SARM_5',pt),SARM[st])
if __name__=='__main__':
    T={'v1 2-D, SARM':ev(L1.points,sarm)}
    for t in sys.argv[1:]:
        T[f'{t} SARM' if t.startswith('linc') else f'{t} HOMBA']=ev(lambda k,X,Y,t=t:L2.points(k,X,Y,t),sarm if t.startswith('linc') else homba('mac_homba'))
        if t.startswith('mac'): T[f'{t} SARM']=ev(lambda k,X,Y,t=t:L2.points(k,X,Y,t),msarm)
        if t.startswith('linc') and os.path.exists('../out/template/HOMBA_BG.nii.gz'): T[f'{t} HOMBA indirect']=ev(lambda k,X,Y,t=t:L2.points(k,X,Y,t),homba('HOMBA_BG'))
    show(T)
