"""How the Nissl series lies between the tracer series: place of each section on the other series' numbers, from likeness (parabola), without the template"""
import numpy as np
from order_test import mat
for s,t in (('N','F'),('F','N')):
    m=mat(s,t,'cerebrum'); o=[]
    for n in range(3,40):
        if n not in m.index: continue
        r=m.loc[n].dropna(); r=r[(r.index<40)]; k=r.idxmax(); x=[k-1,k,k+1]
        if any(i not in r.index for i in x): continue
        a=np.polyfit([-1,0,1],[r[i] for i in x],2); o.append((n,k-a[1]/2/a[0]-n))
    o=np.array(o); print(s,'on',t,'numbers: offset median',np.median(o[:,1]).round(2),'by part',[(f'{a}-{b}',np.median(o[(o[:,0]>=a)&(o[:,0]<=b),1]).round(2)) for a,b in ((3,8),(9,14),(15,20),(21,28),(29,34),(35,39))]); print('  ',' '.join(f'{int(a)}:{b:+.2f}' for a,b in o))
