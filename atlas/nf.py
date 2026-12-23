"""Template-free order check: every Nissl piece against every tracer piece of the same kind (2-D affine, same cost)."""
import torch,numpy as np,pandas as pd,poseg as G
s=G.Search(); d=s.d; R=[]
for i in d.index[d.series=='N']:
    j=d.index[(d.series=='F')&(d.piece==d.piece[i])&((s.ar.cpu().numpy()/float(s.ar[i])>.4)&(s.ar.cpu().numpy()/float(s.ar[i])<2.5))]
    if not len(j): continue
    z=torch.zeros(len(j),6,device='cuda'); sc,x,_=G.fit(s.f[i][None].expand(len(j),-1,-1,-1),s.f[j.values],z)
    for a,b in zip(j,sc.cpu().numpy()): R.append((d.section[i],d.piece[i],d.section[a],float(b)))
r=pd.DataFrame(R,columns='N piece F score'.split()); r.to_csv('../out/pose/nf.tsv',sep='\t',index=False)
for (n,p),g in r.groupby(['N','piece']):
    g=g.sort_values('score',ascending=False).head(4); print(n,p,' '.join(f'{a}:{b:.3f}' for a,b in zip(g.F,g.score)))
