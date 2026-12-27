"""Is the number order right? For each section of a series: where between the others does it fit best (likeness to both neighbors), against the place its number gives. Beside it, the other series (most alike sections) and the depth in the template, both found without any order. -> ../out/pose/order_test.tsv"""
import numpy as np,pandas as pd
d=pd.read_csv('../out/pose/order_pairs.tsv',sep='\t'); z=np.load('../out/pose/free.npz'); q=pd.read_csv('../out/pose/free.npz.tsv',sep='\t')
S=np.nan_to_num(z['S'],nan=-1); W=z['W']; best=S.max(2).mean(1).argmax(); q['depth']=W[S[best].argmax(1)]
MED={'F':range(68,73),'N':range(72,75)}
part=lambda s,n,p:'medulla' if p=='H' and n in MED[s] else 'hindbrain' if p=='H' else 'cerebrum'
d['part']=[part(a,b,c) for a,b,c in zip(d.series,d.section,d.piece)]; d['part2']=[part(a,b,c) for a,b,c in zip(d.series2,d.section2,d.piece)]; d=d[d.part==d.part2]
q['part']=[part(a,b,c) for a,b,c in zip(q.series,q.section,q.piece)]; Q=q.groupby(['part','series','section']).agg(area=('area_mm2','sum'),depth=('depth','mean'),pieces=('piece','sum'))
def mat(s,t,p):
    g=d[(d.series==s)&(d.series2==t)&(d.part==p)].copy(); g['w']=np.sqrt(g.area); g['x']=g.score*g.w
    m=g.groupby(['section','section2'])[['x','w']].sum(); return (m.x/m.w).unstack()
if __name__=='__main__':
    rows=[]
    for p in ('cerebrum','hindbrain','medulla'):
        for s in 'FN':
            m=mat(s,s,p); m=m.reindex(columns=m.index); m=(m+m.T)/2; n=mat(s,'N' if s=='F' else 'F',p).reindex(m.index); L=list(m.index); C=1-m.fillna(0).values; np.fill_diagonal(C,0); k=len(L)
            for i,sec in enumerate(L):
                r=[j for j in range(k) if j!=i]; t=[L[j] for j in r]; cost=[]
                for g in range(k):
                    a=r[g-1] if g else None; b=r[g] if g<k-1 else None
                    cost.append(C[a,i]+C[i,b]-C[a,b] if a is not None and b is not None else C[i,b if a is None else a])
                cost=np.array(cost); g=int(cost.argmin()); top=n.loc[sec].dropna().sort_values(ascending=False).head(3); pl=lambda g:f'{t[g-1] if g else "-"}|{t[g] if g<len(t) else "-"}'
                rows.append(dict(part=p,series=s,section=sec,area=round(Q.area[p,s,sec]),pieces=Q.pieces[p,s,sec],number_place=pl(i),best_place=pl(g),steps=g-i,gain=round(float(cost[i]-cost[g]),3),depth=round(Q.depth[p,s,sec],1),other=' '.join(f'{a}:{b:.2f}' for a,b in top.items())))
    r=pd.DataFrame(rows); r.to_csv('../out/pose/order_test.tsv',sep='\t',index=False); pd.set_option('display.width',250,'display.max_rows',400); print(r.to_string(index=False))
