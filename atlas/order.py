"""Likeness of every section with every other of the same kind of piece (2-D affine, same cost as nf.py), without the template. Order by number is then tested, not assumed. -> ../out/pose/order_pairs.tsv"""
import torch,numpy as np,pandas as pd,poseg as G
s=G.Search(); d=s.d; ar=s.ar.cpu().numpy(); R=[]
for i in d.index:
    j=d.index[(d.piece==d.piece[i])&(d.index!=i)&(ar/ar[i]>.4)&(ar/ar[i]<2.5)]
    if not len(j): continue
    sc,x,_=G.fit(s.f[i][None].expand(len(j),-1,-1,-1),s.f[j.values],torch.zeros(len(j),6,device='cuda'))
    for a,b,q in zip(j,sc.cpu().numpy(),x.cpu().numpy()): R.append((d.image[i],d.series[i],d.section[i],d.piece[i],round(float(ar[i]),1),d.image[a],d.series[a],d.section[a],round(float(ar[a]),1),round(float(b),4),round(float(q[3]+q[4]),4)))
pd.DataFrame(R,columns='image series section piece area image2 series2 section2 area2 score log_area'.split()).to_csv('../out/pose/order_pairs.tsv',sep='\t',index=False); print(len(R))
