"""Depth of the same section from bright and dark field (same tissue): an error of the template depth that needs no order."""
from depth2_test import *
a,W,TL=load('DF'); b,_,_=load('BF')
for nm,reg,L in (('sections 3-39','X',range(3,40)),('cerebrum after 40','X',range(42,56)),('hindbrain, whole','H',[*range(56,63)]),('cerebellum only','C',range(63,68)),('medulla','B',range(68,73))):
    d=[]
    for s in L:
        x=[(best(r['all',reg,s])) for r in (a,b) if ('all',reg,s) in r]
        if len(x)==2: t=int((x[0][0]+x[1][0]).argmax()); d.append(W[x[1][1][t]]-W[x[0][1][t]])
    d=np.array(d); print(nm,'n',len(d),'median |difference|',np.median(abs(d)),'SD',d.std().round(2),'largest',abs(d).max(),d.tolist())
