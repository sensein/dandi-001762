"""Which order each group follows, number or images. Sets the depth of its sections in ../out/v2/pieces.tsv; every other section stays where it is.
order_state.py set number|images GROUP...|all   -> writes ../out/order_state.json, prints and writes ../out/changed.txt (pieces to fit again)
Start point: the fit with eight groups in image order (pieces_images.tsv, v2_images/). In number order the sections of a group share the same depths, sorted by number;
nissl 45-47 have no free depths between 44 and 48, so they are spread evenly between them and nothing else moves."""
import sys,json,os,shutil,glob,numpy as np,pandas as pd
V='../out/v2/'; B='../out/v2_images/'; SF='../out/order_state.json'
G={'F50/51':('F',[50,51],[51,50]),'F54/55':('F',[54,55],[55,54]),'F59/60':('F',[59,60],[60,59]),'F66':('F',[64,65,66],[66,64,65]),'N41/42':('N',[41,42],[42,41]),'N43/44':('N',[43,44],[44,43]),'N45-47':('N',[45,46,47],[45,46,47]),'N51-55':('N',[51,52,53,54,55],[52,51,55,53,54]),'N69':('N',[67,68,69],[69,67,68]),'N73/74':('N',[73,74],[74,73])}
GROUP={(s,n):g for g,(s,a,b) in G.items() for n in a}
def state(): return json.load(open(SF)) if os.path.exists(SF) else {g:'images' if g not in('F54/55','N73/74') else 'number' for g in G}
def depths(st):
    """(series, section) -> depth, level, both before the added error"""
    d=pd.read_csv(V+'pieces_images.tsv',sep='\t'); o={}
    at=lambda s,n:d[(d.series==s)&(d.section==n)].iloc[0]
    for g,(s,a,b) in G.items():
        if g in('N73/74','N45-47'): continue
        z=sorted([(float(at(s,n).w),float(at(s,n).L)) for n in a])
        for n,x in zip(a if st[g]=='number' else b,z): o[s,n]=x
    if st['N45-47']=='number':
        lo=max(o['N',43],o['N',44]); hi=(float(at('N',48).w),float(at('N',48).L))
        for i,n in enumerate((45,46,47),1): o['N',n]=tuple(lo[k]+(hi[k]-lo[k])*i/4 for k in(0,1))
    else:
        for n in(45,46,47): o['N',n]=(float(at('N',n).w),float(at('N',n).L))
    return o
if __name__=='__main__':
    if not os.path.exists(V+'pieces_images.tsv'):
        shutil.copy(V+'pieces.tsv',V+'pieces_images.tsv'); os.makedirs(B,exist_ok=True); d=pd.read_csv(V+'pieces.tsv',sep='\t')
        for r in d.itertuples():
            if (r.series,r.section) in GROUP:
                for f in glob.glob(V+f'*_{r.image}_{r.piece}.np*'): shutil.copy(f,B)
    st=state(); want=sys.argv[2]
    for g in (G if sys.argv[3:]==['all'] else sys.argv[3:]): st[g]=want
    o=depths(st); im=depths({g:'images' for g in G}); nu=depths({g:'number' for g in G}); d=pd.read_csv(V+'pieces.tsv',sep='\t'); b=pd.read_csv(V+'pieces_images.tsv',sep='\t').set_index(['image','piece']); ch=[]; d['L']=d.L.astype(float)
    for i,r in d.iterrows():
        k=(r.series,r.section)
        if k not in o: continue
        w,L=o[k]; delta=abs(im[k][0]-nu[k][0]); r0=b.loc[(r.image,r.piece)]
        if abs(r.w-w)>1e-6:
            if abs(r0.w-w)<1e-6:
                for f in glob.glob(B+f'*_{r.image}_{r.piece}.np*'): shutil.copy(f,V)
                ch.append((r.image,r.piece,'restored',r.w,w))
            else: ch.append((r.image,r.piece,'fit',r.w,w))
        d.loc[i,['w','L']]=w,L; d.loc[i,'w_sd']=round(float(np.hypot(r0.w_sd,delta)),2)
    d.to_csv(V+'pieces.tsv',sep='\t',index=False); json.dump(st,open(SF,'w'),indent=1); c=pd.DataFrame(ch,columns='image piece do before after'.split()); c.to_csv('../out/changed.tsv',sep='\t',index=False); print(st); print(c.to_string())
