"""Ten groups against controls (same change of order shifted over sections 3-39): gain = likeness of the steps only in the image order minus the steps only in the number order. Within the series: likeness itself. Across the series: likeness of profiles (how a section resembles each section of the other series; no order of the other series is used). -> ../out/pose/p2_test.tsv"""
import pandas as pd,numpy as np,sys
from groups import *
H=lambda k:k in HIND; med=lambda s,n:n in ({'F':range(68,73),'N':range(72,75)}[s])
def mats(A,B,col):
    d=pd.read_csv(f'../out/pose/p2_{A}_{B}.tsv',sep='\t'); sa,sb=('N' if A=='N' else 'F'),('N' if B=='N' else 'F'); o={}
    for h in (False,True):
        g=d[(d.piece=='H')==h].copy(); 
        if h: g=g[[med(sa,x)==med(sb,y) for x,y in zip(g.s1,g.s2)]]
        g['w']=np.sqrt(g.a1); g['x']=g[col]*g.w; m=g.groupby(['s1','s2'])[['x','w']].sum(); m=(m.x/m.w).unstack()
        if A==B: ix=sorted(set(m.index)|set(m.columns)); m=m.reindex(index=ix,columns=ix); m=(m+m.T)/2
        o[h]=m
    return o
def prof(m):
    """correlation between rows over the columns both have (at least 5)"""
    v=m.values; n=len(v); o=np.full((n,n),np.nan)
    for i in range(n):
        for j in range(n):
            k=np.isfinite(v[i])&np.isfinite(v[j])
            if i!=j and k.sum()>=5: o[i,j]=np.corrcoef(v[i,k],v[j,k])[0,1]
    return pd.DataFrame(o,m.index,m.index)
def gain(m,e,k=0):
    try: a=[m.at[x+k,y+k] for x,y in e[0]]; b=[m.at[x+k,y+k] for x,y in e[1]]
    except KeyError: return np.nan
    return float(np.mean(b)-np.mean(a))
def both(a,b): return {h:(a[h].reindex_like(b[h])+b[h])/2 for h in a}
def views(col):
    dd,bb,nn,dn,bn=[mats(*x,col) for x in (('DF','DF'),('BF','BF'),('N','N'),('DF','N'),('BF','N'))]; P=lambda m,t=False:{h:prof(m[h].T if t else m[h]) for h in m}
    return {('F','DF'):dd,('F','BF'):bb,('F','both'):both(bb,dd),('F','N by DF'):P(dn),('F','N by BF'):P(bn),('N','N'):nn,('N','F DF'):P(dn,True),('N','F BF'):P(bn,True),('N','F both'):{h:(P(dn,True)[h]+P(bn,True)[h])/2 for h in (False,True)}}
if __name__=='__main__':
    R=[]
    for col in ('s0.5','s0.25','s0.1','t0.5','t0.25','t0.1'):
        V=views(col)
        for name,s,a,b in G:
            e=edges(a,b)
            for (q,v),m in V.items():
                if q!=s: continue
                g=gain(m[H(name)],e); c=np.array([gain(m[False],e,k) for k in shifts(a)]); c=c[np.isfinite(c)]
                R.append(dict(group=name,view=v,grid=col,gain=round(g,4),n_ctrl=len(c),false_alarm=round(float((c>0).mean()),3),ctrl_mean=round(c.mean(),4),ctrl_sd=round(c.std(ddof=1),4),ctrl_max=round(c.max(),4),share_ctrl_as_high=round(float((c>=g).mean()),3)))
    r=pd.DataFrame(R); r.to_csv('../out/pose/p2_test.tsv',sep='\t',index=False); pd.set_option('display.width',250,'display.max_rows',900)
    print(r.pivot_table(index=['group','view'],columns='grid',values='gain',sort=False).to_string()); print(r.pivot_table(index=['group','view'],columns='grid',values='false_alarm',sort=False).to_string()); print(r[r.grid.isin(['s0.5','s0.1'])].to_string(index=False))
