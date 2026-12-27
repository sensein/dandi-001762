"""Where the sets have the same structure: overlap (Dice) of each pair on each section. Agreement between atlases is not accuracy. agree21.py IMAGE..."""
import sys,itertools,numpy as np,pandas as pd
from maps import O,WM,eyes,under,d99
T=dict(eyes()); D=d99(); n=lambda x:[int(i) for i,r in D.iterrows() if x in r['name']]
k=pd.read_csv(O+'seg-ARM_dseg.tsv',sep='\t'); T['accumbens']=(k[k.name.str.contains('accumbens')&(k['index']%1000<500)]['index'].astype(int).tolist(),n('nucleus accumbens'),[129,130]); T['claustrum']=(k[k.name.str.contains('claustrum')&(k['index']%1000<500)]['index'].astype(int).tolist(),n('claustrum'),None); T['V1']=(k[k.name.str.contains('V1')&(k['index']%1000<500)]['index'].astype(int).tolist(),[332],None)
R=[]
for img in sys.argv[1:]:
    z=np.load(O+img+'.npz'); px=(32*.438748/1e3)**2
    for s,q in T.items():
        m={a:np.isin(np.where((z[a]<WM)&(z[a]%1000>=500),z[a]-500,z[a]) if a=='ARM' else z[a],t) for a,t in zip(('ARM','D99','HOMBA'),q) if t}
        r=dict(image=img,structure=s,**{a+'_mm2':round(v.sum()*px,2) for a,v in m.items()})
        for a,b in itertools.combinations(m,2):
            if m[a].any() or m[b].any(): r[f'{a}-{b}']=round(2*(m[a]&m[b]).sum()/(m[a].sum()+m[b].sum()),2)
        if any(v.any() for v in m.values()): R.append(r)
t=pd.DataFrame(R); t.to_csv(O+'agreement.tsv',sep='\t',index=False); print(t.to_string(index=False))
