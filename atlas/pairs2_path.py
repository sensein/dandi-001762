"""Best path through all sections of a block after 40, found without any starting order (exact search; the first section by number is the start, the end is free). Same search on blocks of sections 3-39 as a control."""
from pairs2_test import *
def path(m,L):
    S=m.reindex(index=L,columns=L).values; n=len(L); S=np.where(np.isfinite(S),S,-1.); np.fill_diagonal(S,0); f=np.full((1<<n,n),-1e9); p=np.zeros((1<<n,n),np.int8); f[1,0]=0
    for M in range(1,1<<n,2):
        c=f[M]; on=c>-1e8
        if not on.any(): continue
        v=np.where(on[:,None],c[:,None]+S,-1e9); b=v.max(0); a=v.argmax(0)
        for j in range(n):
            if not M>>j&1 and b[j]>f[M|1<<j,j]: f[M|1<<j,j]=b[j]; p[M|1<<j,j]=a[j]
    M=(1<<n)-1; j=int(f[M].argmax()); o=[]
    while len(o)<n: o.append(L[j]); k=p[M,j]; M^=1<<j; j=int(k)
    return o[::-1]
B=[('F',False,[*range(42,56)]),('F',True,[*range(56,68)]),('F',True,[*range(68,73)]),('N',False,[*range(41,58)]),('N',True,[*range(58,72)]),('N',True,[72,73,74]),('F',False,[*range(15,29)]),('F',False,[x for x in range(30,40)]),('N',False,[*range(3,15)]),('N',False,[*range(15,31)]),('N',False,[*range(24,40)]),('F',False,[*range(3,15)])]
for col in ('s0.5','s0.1'):
    V=views(col)
    for s,h,L in B:
        if h and L[0] in (68,72): pass
        for (q,v),m in V.items():
            if q==s: M=m[h]; l=[x for x in L if x in M.index]; print(col,s,v,'hind' if h else 'cereb',' '.join(map(str,path(M,l))),flush=True)
