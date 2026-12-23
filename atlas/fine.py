import numpy as np,poseg as G,sys
from levels import level
W=np.arange(-36,36+1e-6,.25)
for part in sys.argv[1:]:
    s=G.Search((lambda d:d.piece!='H') if part=='C' else (lambda d:d.piece=='H')); L=np.array([level(a,b,c) for a,b,c in zip(s.d.series,s.d.section,s.d.piece)]); n=(s.d.series=='N').values
    w=(-31.83+.913*(L-.45*n)) if part=='C' else (-37.8+1.083*(L-.45*n))
    A=[(p,y) for p in(18,20,21,22,24) for y in(-1.5,-.5,.5)] if part=='C' else [(p,y) for p in(4,8,12,16,20,24) for y in(-1.5,0)]
    R=[s.run(p,y,W,(w,3.5 if part=='C' else 9)) for p,y in A]; np.savez_compressed(f'../out/pose/fine{part}.npz',S=np.array([r[0] for r in R]),X=np.array([r[1] for r in R]),ang=np.array(A,float),W=W); s.d.to_csv(f'../out/pose/fine{part}.npz.tsv',sep='\t',index=False); print(part,'done',flush=True)
