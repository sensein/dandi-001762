"""Does the template place the sections of a group in the number order or in the image order? One tilt per window, chosen by the sum of best likeness (independent of the order). D = mean depth difference (mm) of the pairs that differ, positive = for the images. Controls: same change of order over sections 3-39. Main result = mean likeness of all contrasts; each contrast alone beside it. FINE=mac16|photo15 in the environment. -> ../out/pose/d3_test_<FINE>.tsv"""
import numpy as np,pandas as pd,sys,os
from groups import *
C_=os.environ['FINE']; CON=[C_]; CON=[c for c in CON if all(os.path.exists(f'../out/pose/d3_{k}_{c}.npz') for k in (sys.argv[1].split(',') if len(sys.argv)>1 else ['DF','BF','N']))]; KS=sys.argv[1].split(',') if len(sys.argv)>1 else ['DF','BF','N']
def load(k):
    o={}; d=None
    for c in CON:
        z=np.load(f'../out/pose/d3_{k}_{c}.npz'); d=pd.read_csv(f'../out/pose/d3_{k}_{c}.tsv',sep='\t'); o[c]=z['S']; W=z['W']; TL=z['tilt']
    sh=np.stack([o[c] for c in CON]); o['all']=sh.mean(0)          # nan if one contrast has no value there
    r={}
    for c,S in o.items():
        for h,reg in ((False,'LRW'),(True,'H'),(True,'B'),(True,'C')):
            q=d[(d.piece=='H')==h]; q=q[q.reg.isin(list(reg))]
            for s,g in q.groupby('section'):
                w=g.area_mm2.values; v=S[:,g.index.values]; r[c,reg if h else 'X',s]=np.einsum('tpd,p->td',v,w/w.sum())      # both halves needed
    return r,W,TL
def best(cur):
    """tilt x depth -> best likeness and depth per tilt"""
    v=np.nan_to_num(cur,nan=-1); return v.max(1),v.argmax(1)
def window(r,W,c,reg,secs):
    k=[s for s in secs if (c,reg,s) in r]; 
    if len(k)<len(secs): return None
    B=[best(r[c,reg,s]) for s in k]; tot=sum(b[0] for b in B); t=int(tot.argmax()); return t,tot/len(k),{s:W[b[1]] for s,b in zip(k,B)}
def D(dep,t,disc,k=0): return float(np.mean([dep[y+k][t]-dep[x+k][t] for x,y in disc]))     # x before y by images; depth rises with number (checked on 3-39)
if __name__=='__main__':
    R=[]; T=[]; DAT={k:load(k) for k in KS}
    for k in KS:
        r,W,TL=DAT[k]; near=[[j for j in range(len(TL)) if abs(TL[j]-TL[i])[0]<=5 and abs(TL[j]-TL[i])[1]<=4] for i in range(len(TL))]
        for c in ['all']:
            st=[]    # neighbor steps in 3-39, window of 4
            for n in range(4,38):
                w=window(r,W,c,'X',range(n-1,n+3))
                if w: st.append(w[2][n+1][w[0]]-w[2][n][w[0]])
            st=np.array(st); print(k,c,'steps 3-39: n',len(st),'mean',st.mean().round(2),'sd',st.std().round(2),'reversed',(st<0).sum(),'zero',(st==0).sum())
            for reg,runs in (('H',([56,57,58],[61,62,63],[67,68],[68,69,70,71,72]) if k!='N' else ([58,59,60,61,62,63,64,65,66],[70,71])),('C',([61,62,63],) if k!='N' else ([62,63,64,65,66],[70,71])),('B',([56,57,58],) if k!='N' else ([58,59,60,61],)),('medulla B',([68,69,70,71,72],) if k!='N' else ())):
                hh=[]
                for run in runs:
                    w=window(r,W,c,reg[-1],run)
                    if w: hh+=[w[2][b][w[0]]-w[2][a][w[0]] for a,b in zip(run,run[1:])]
                if hh: hh=np.array(hh); print('   hindbrain, unflagged neighbors, part',reg,': n',len(hh),'mean',hh.mean().round(2),'sd',hh.std().round(2),'reversed',(hh<0).sum(),hh.round(2).tolist())
            ca=[]
            for run in (range(42,50),) if k!='N' else ([48,49,50],): 
                w=window(r,W,c,'X',list(run)); ca+=[w[2][b][w[0]]-w[2][a][w[0]] for a,b in zip(run,list(run)[1:])] if w else []
            print('   cerebrum steps of unflagged neighbors after 40:',np.round(ca,2).tolist())
            for name,s,a,b in G:
                if (s=='N')!=(k=='N'): continue
                ds=discordant(a,b); con=[]
                for q in shifts(a,skip=(23,) if k=='BF' else ()):
                    w=window(r,W,c,'X',[x+q for x in a])
                    if w: con.append(D(w[2],w[0],ds,q))
                con=np.array(con)
                for reg in (('H','B','C') if name in HIND else ('X',)):
                    w=window(r,W,c,reg,a)
                    if w is None: continue
                    t=w[0]; d=D(w[2],t,ds); al=[D(w[2],j,ds) for j in near[t]]; sd=con.std(ddof=1); keep=np.mean(np.sign(al)==np.sign(d)); edge=[x for x in a if abs(W[0]-w[2][x][t])<.3]
                    v='cannot tell' if abs(d)<1.64*sd or keep<.8 else 'images' if d>0 else 'number'
                    R.append(dict(group=name,kind=k,contrast=c,part=reg,likeness=round(float(w[1][t]),3),tilt=f'{TL[t][0]}/{TL[t][1]}',D=round(d,2),D_tilts=f'{min(al):.2f}..{max(al):.2f}',ctrl_n=len(con),ctrl_mean=round(con.mean(),2),ctrl_sd=round(sd,2),false_alarm=round(float((con>0).mean()),3),says=v))
                    for x in a:
                        cv=np.nan_to_num(r[c,reg,x][t],nan=-1); ok=W[cv>=cv.max()-.01]; T.append(dict(group=name,kind=k,contrast=c,part=reg,section=x,depth=W[cv.argmax()],within_01=f'{ok.min()}..{ok.max()}',likeness=round(float(cv.max()),3),tilts=f'{min(w[2][x][j] for j in near[t])}..{max(w[2][x][j] for j in near[t])}'))
    r=pd.DataFrame(R); r.to_csv('../out/pose/d3_test_'+C_+'.tsv',sep='\t',index=False); T=pd.DataFrame(T); T.to_csv('../out/pose/d3_depth_'+C_+'.tsv',sep='\t',index=False); pd.set_option('display.width',250,'display.max_rows',900); print(r.to_string(index=False)); print(T[T.contrast=='all'].to_string(index=False))
