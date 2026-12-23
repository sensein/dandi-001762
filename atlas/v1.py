"""V1 border from Nissl layers (set by Claude by eye before any atlas overlay of these sections was seen) against the atlas V1 border."""
import json,time,numpy as np,labels as Lb,os
from scipy import ndimage as ndi
f='../out/marks/v1.json'
if not os.path.exists(f): json.dump(dict(set_at=time.strftime('%F %T'),points={'mr243Nissl_c09_s45n':dict(L_calc_dorsal=[18.9,19.7],L_calc_ventral=[14.9,16.0],R_calc_dorsal=[29.9,17.4],R_calc_ventral=[35.0,15.7]),'mr243Nissl_c09_s47n':dict(L_calc_dorsal=[18.3,17.2],L_calc_ventral=[13.25,15.5],R_calc_dorsal=[26.3,16.8],R_calc_ventral=[32.2,15.7],L_operculum_dorsal=[17.4,1.9],R_operculum_dorsal=[27.4,2.8])}),open(f,'w'),indent=1)
D=[]
for im,ps in json.load(open(f))['points'].items():
    for n,(x,y) in ps.items():
        k=f'{im}_{n[0]}'; P=.05; X,Y=np.meshgrid(np.arange(x-9,x+9,P),np.arange(y-9,y+9,P)); a=Lb.vote('CHARM_6',Lb.points(k,X,Y)); v=a==246; o=(a>0)&~v; b=v&ndi.binary_dilation(o,iterations=6)
        d=np.hypot(X-x,Y-y)[b]; q=a[180,180]; D.append(d.min() if len(d) else np.nan); print(im[-4:],n,'nearest atlas V1 border',round(float(D[-1]),2) if len(d) else '>9','mm; atlas label at the point',q)
D=np.array(D); print('median',np.nanmedian(D).round(2),'range',np.nanmin(D).round(2),np.nanmax(D).round(2),'none within 9 mm:',np.isnan(D).sum())
