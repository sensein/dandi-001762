"""Parts of the larger groups, and a second set of controls: swaps of neighbors among unflagged sections after 40."""
from pairs2_test import *
SUB=[('N45-47 inner order','N',[56,45,46,47,57],[56,45,47,46,57]),('N51/52 alone','N',[50,51,52,53],[50,52,51,53]),('N55 before 53 alone','N',[51,53,54,55,56],[51,55,53,54,56]),('N69 before 67 only (number: after 68)','N',[66,67,68,69,70],[66,69,67,68,70])]
RUNS=[('F',False,range(42,50)),('F',True,[56,57,58]),('F',True,[61,62,63]),('F',True,range(68,73)),('N',False,[40]),('N',True,range(58,67)),('N',False,[48,49,50])]
R=[]
for col in ('s0.5','s0.25','s0.1'):
    V=views(col)
    for n,s,a,b in SUB:
        e=edges(a,b); ctl=edges([sorted(a)[0]*0+i for i in range(len(a))],[a.index(x) for x in b])
        for (q,v),m in V.items():
            if q==s: c=np.array([gain(m[False],ctl,k) for k in range(3,40-len(a)+1)]); c=c[np.isfinite(c)]; R.append((n,v,col,round(gain(m[False],e),4),round(float((c>0).mean()),3),round(c.max(),4),round(c.mean(),4)))
    for (q,v),m in V.items():
        L=[]
        for s,h,run in RUNS:
            run=list(run)
            if s!=q: continue
            for i in range(len(run)-3): w=run[i:i+4]; L.append((round(gain(m[h],edges(w,[w[0],w[2],w[1],w[3]])),3),f'{w[1]}/{w[2]}'))
        L=[x for x in L if np.isfinite(x[0])]; print(col,q,v,'unflagged after 40: above 0:',sum(x[0]>0 for x in L),'of',len(L),L)
r=pd.DataFrame(R,columns='test view grid gain false_alarm ctrl_max ctrl_mean'.split()); r.to_csv('../out/pose/p2_more.tsv',sep='\t',index=False); print(r.to_string(index=False))
