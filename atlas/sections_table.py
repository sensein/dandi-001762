"""One row per section: order by number (kept), order the images suggest, part, flag. The two series are merged so that neighbors are alike, each kept in its order. -> ../out/sections.tsv (first version: order only; regions and mm follow)"""
import numpy as np,pandas as pd
from order_test import mat,part,Q
fl=pd.read_csv('../out/pose/order_flags.tsv',sep='\t'); im=pd.read_csv('../../info/images.tsv',sep='\t')
def merge(A,B,p):
    m={(a,b):v for t in (('F','N'),('N','F')) for (a,b),v in ((( (t[0],i),(t[1],j)),x) for i,r in mat(*t,p).iterrows() for j,x in r.dropna().items())}
    for s in 'FN':
        for i,r in mat(s,s,p).iterrows():
            for j,x in r.dropna().items(): m[((s,i),(s,j))]=x
    w=lambda a,b:(m.get((a,b),0)+m.get((b,a),0))/2; n,k=len(A),len(B); D={(0,0,None):(0,None)}
    for i in range(n+1):
        for j in range(k+1):
            for last in ((A[i-1] if i else None),(B[j-1] if j else None)):
                if last is None: continue
                pi,pj=(i-1,j) if last in A else (i,j-1); c=[]
                for pl in {A[pi-1] if pi else None,B[pj-1] if pj else None}|({None} if pi==pj==0 else set()):
                    if (pi,pj,pl) in D: c.append((D[pi,pj,pl][0]+(w(pl,last) if pl else 0),(pi,pj,pl)))
                if c: D[i,j,last]=max(c,key=lambda x:x[0])
    e=max((x for x in D if x[0]==n and x[1]==k),key=lambda x:D[x][0]); o=[]; tot=D[e][0]
    while e and e[2]: o.append(e[2]); e=D[e][1]
    return o[::-1],tot/(n+k-1)
# sections that would move, by group (named by its second section)
MOVED={('F','cerebrum',50):(50,51),('F','cerebrum',53):(54,55),('F','hindbrain',59):(59,60),('F','hindbrain',64):(66,),('N','cerebrum',41):(41,42),('N','cerebrum',43):(43,44),('N','cerebrum',45):(45,46,47),('N','cerebrum',51):(51,52,55),('N','hindbrain',67):(69,),('N','medulla',73):(73,74)}
rows=[]; pos=0
for p in ('cerebrum','hindbrain','medulla'):
    N=[('N',n) for n in Q.loc[p,'N'].index]; F=[('F',n) for n in Q.loc[p,'F'].index]; new={}
    for s,L in (('N',N),('F',F)):
        o=[x[1] for x in L]
        for r in fl[(fl.part==p)&(fl.series==s)].itertuples():
            a,b=[list(map(int,x.split())) for x in (r.by_number,r.by_images)]
            if s=='N' and p=='cerebrum' and 57 in a: a=[x for x in a if x in(45,46,47)]; o=[x for x in o if x not in a]; i=o.index(57); o[i:i]=[45,47,46]; continue
            i=[o.index(x) for x in a]; cur=sorted(i); lst=[x for x in b if x in o]
            for q,x in zip(cur,lst): o[q]=x
        new[s]=o
    byn,t1=merge(N,F,p); byi,t2=merge([('N',n) for n in new['N']],[('F',n) for n in new['F']],p); print(p,'likeness of neighbors: by number',round(t1,3),'by images',round(t2,3)); print('  N',new['N'][-20:],'\n  F',new['F'][-20:])
    alt={x:i for i,x in enumerate(byi)}
    for i,(s,n) in enumerate(byn):
        f=fl[(fl.part==p)&(fl.series==s)&np.array([n in MOVED.get((s,p,int(a.split()[1])),()) for a in fl.by_number])]
        rows.append(dict(order=pos+i+1,series='Nissl' if s=='N' else 'tracer',sample_id=f'sample-{"c09" if s=="N" else "c19"}s{n:02d}',section=n,part=p,pieces=Q.pieces[p,s,n],order_by_images=pos+alt[(s,n)]+1,flag='order' if len(f) else '',views_against_number=int(f.views_for_images.max()) if len(f) else 0,picture=f'order_{s}_{p}_{f.by_number.iloc[0].split()[1]}.png' if len(f) else ''))
    pos+=len(byn)
for s,n in (('tracer',73),('tracer',74),('Nissl',75)): rows.append(dict(order='',series=s,sample_id=f'sample-{"c09" if s=="Nissl" else "c19"}s{n}',section=n,part='loose pieces',pieces='',order_by_images='',flag='no place',views_against_number=0,picture=''))
r=pd.DataFrame(rows); r.to_csv('../out/sections.tsv',sep='\t',index=False); print(r[r.flag!=''].to_string()); print(' '.join(f'{a[0]}{b}' for a,b in zip(r.series,r.section)))
