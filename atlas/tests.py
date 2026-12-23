"""Final test of the chosen mapping. Third and fourth mark sets were not used for any choice. Writes out/tests.json"""
import json,numpy as np,pandas as pd,cv2,sys
from scipy import ndimage as ndi
import labels as L1, labels2 as L2, eval2 as E, v1b
DEEP,CTX=sys.argv[1:3]
E.sets['third']=json.load(open('../out/marks2/marks3.json'))['sections']; E.SARM.update(amygdala=None,GPi=None)
def lab(st,pt):
    if st=='amygdala': return L1.vote('SARM_2',pt)==16
    if st=='GPi': return L1.vote('SARM_6',pt)==57
    if st=='pallidum': return np.isin(L1.vote('SARM_6',pt),(56,57))
    return E.sarm(st,pt)
HO=dict(E.HO,GPi=[133]); hl=lambda st,pt: np.isin(L2.vote('HOMBA_BG',pt),HO[st]) if st in HO else None
D=lambda k,X,Y:L2.points(k,X,Y,DEEP); w=('first','second','third'); a=E.ev(D,lab,w); b=E.ev(D,hl,w); out={}
for n,t in(('SARM/CHARM',a),('HOMBA',b)):
    print(n); g=t.groupby(['structure','set'],sort=False).agg(outlines=('dice','size'),dice=('dice','median'),border=('border','median'),worst=('border','max'),missed=('border',lambda x:int(x.isna().sum()))).round(2); print(g.to_string()); f=t.copy(); g2=f.groupby('structure').agg(outlines=('dice','size'),dice_median=('dice','median'),border_median_mm=('border','median'),border_worst_mm=('border','max'),missed=('border',lambda x:int(x.isna().sum())),sections=('section',lambda x:' '.join(sorted(set(x))))).round(2); out[n]=g2.to_dict('index')
    print(t[t.border.isna()|(t.border>.7)].round(2).to_string())
C=lambda k,X,Y:L2.points(k,X,Y,CTX); v=v1b.run(C); 
j=json.load(open('../out/marks2/marks4.json'))['points']; o={}
for im,ps in j.items():
    for n,(x,y) in ps.items():
        P=.06; X,Y=np.meshgrid(np.arange(x-8,x+8,P),np.arange(y-8,y+8,P)); q=L1.vote('CHARM_6',C(f'{im}_{n[0]}',X,Y)); m=q==246; r=(q>0)&~m; e=m&ndi.binary_dilation(r,iterations=6); d=np.hypot(X-x,Y-y)[e]; o[im[-4:]+' '+n]=float(d.min()) if len(d) else 8.
print('V1, final set',{k:round(x,2) for k,x in o.items()}); allv={**v,**o}; cal=[x for k,x in allv.items() if 'calc' in k]; op=[x for k,x in allv.items() if 'operculum_dorsal' in k]; ov=[x for k,x in allv.items() if 'operculum_ventral' in k]
print('V1 calcarine: n',len(cal),'median',np.median(cal).round(2),'90%',np.percentile(cal,90).round(2),'max',max(cal),'| upper operculum',np.round(op,2),'| lower operculum',np.round(ov,2)); out['V1']=dict(calcarine=dict(n=len(cal),median_mm=round(float(np.median(cal)),2),p90_mm=round(float(np.percentile(cal,90)),2)),operculum_upper=dict(n=len(op),median_mm=round(float(np.median(op)),2)),operculum_lower=dict(n=len(ov),median_mm=round(float(np.median(ov)),2)))
cs={}
for im,s in E.sets['third'].items():
    for n,(x,y) in s['points'].items():
        P=.06; X,Y=np.meshgrid(np.arange(x-8,x+8,P),np.arange(y-8,y+8,P)); q=L1.vote('CHARM_1',C(im+'_W',X,Y)); a1,b1=q==1,q==90; e=(a1&ndi.binary_dilation(b1,iterations=8))|(b1&ndi.binary_dilation(a1,iterations=8)); d=np.hypot(X-x,Y-y)[e]; cs[im[-6:]+' '+n[:1]]=round(float(d.min()),2) if len(d) else None
print('central sulcus floor to frontal/parietal border, mm',cs); out['central_sulcus_mm']=cs; json.dump(out,open('../out/tests.json','w'),indent=1)
