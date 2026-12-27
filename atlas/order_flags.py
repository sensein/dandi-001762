"""Groups where the images speak against the number order: evidence from three views, and a picture of both orders. -> ../out/pose/order_flags.tsv, FIG/order_*.png. python order_flags.py FIG"""
import sys,cv2,numpy as np,pandas as pd,os
from order_test import mat,Q
FIG=sys.argv[1]; os.makedirs(FIG,exist_ok=True); P=.05616; R='../reduced/r128/'
name=lambda s,n:f'mr243FS_c19_s{n:02d}nDF' if s=='F' else f'mr243Nissl_c09_s{n:02d}n'
G=[('cerebrum','F',[49,50,51,52],[49,51,50,52]),('cerebrum','F',[52,53,54,55],[52,53,55,54]),('hindbrain','F',[58,59,60,61],[58,60,59,61]),('hindbrain','F',[63,64,65,66,67],[63,66,64,65,67]),
   ('cerebrum','N',[40,41,42,43],[40,42,41,43]),('cerebrum','N',[42,43,44,48],[42,44,43,48]),('cerebrum','N',[44,45,46,47,48,56,57],[44,48,56,45,47,46,57]),('cerebrum','N',[50,51,52,53,54,55,56],[50,52,51,55,53,54,56]),
   ('hindbrain','N',[66,67,68,69,70],[66,69,67,68,70]),('medulla','N',[72,73,74],[72,74,73])]
def load(s,n):
    f=R+name(s,n)+'.png'; 
    if not os.path.exists(f):
        a=cv2.imread(R+name(s,n)[:-1]+'a.png'); b=cv2.imread(R+name(s,n)[:-1]+'b.png'); 
        if a is None: return np.zeros((50,50,3),np.uint8)
        h=max(a.shape[0],b.shape[0]); p=lambda x:np.vstack([x,np.full((h-x.shape[0],x.shape[1],3),255,np.uint8)]); i=np.hstack([p(a),p(b)])
    else: i=cv2.imread(f)
    if s=='F': i=np.clip(i.astype(float)*min(6,200/max(np.percentile(i.max(2),99),1)),0,255).astype(np.uint8)
    return i
def row(cells,W,f,title):
    I=[cv2.resize(load(s,n),None,fx=f,fy=f,interpolation=cv2.INTER_AREA) for s,n in cells]; H=max(i.shape[0] for i in I)+52; r=np.full((H,W*len(I),3),35,np.uint8); cv2.putText(r,title,(6,18),0,.6,(255,255,255),1,cv2.LINE_AA)
    for k,(i,(s,n)) in enumerate(zip(I,cells)):
        r[46:46+i.shape[0],k*W:k*W+i.shape[1]]=i; cv2.putText(r,f'{"tracer (DF)" if s=="F" else "Nissl"} {n}',(k*W+6,40),0,.55,(120,220,255),1,cv2.LINE_AA)
    return r
out=[]
for p,s,a,b in G:
    m=mat(s,s,p); m=m.reindex(columns=m.index); m=(m+m.T)/2; o='N' if s=='F' else 'F'; n=mat(s,o,p); near=lambda q:float(np.mean([m.loc[x,y] for x,y in zip(q,q[1:])]))
    top={x:int(n.loc[x].dropna().idxmax()) for x in a}; dep={x:Q.depth[p,s,x] for x in a}; ar={x:round(Q.area[p,s,x]) for x in a}
    inv=lambda v,q:sum(v[x]>v[y] for i,x in enumerate(q) for y in q[i+1:]); back=lambda v,q:sum(v[x]>v[y] for x,y in zip(q,q[1:]))
    e=dict(own=near(b)-near(a),other=inv(top,a)-inv(top,b),depth=inv(dep,a)-inv(dep,b)); votes=sum(v>t for v,t in ((e['own'],.01),(e['other'],0),(e['depth'],0)))
    out.append(dict(part=p,series=s,by_number=' '.join(map(str,a)),by_images=' '.join(map(str,b)),likeness_by_number=round(near(a),3),likeness_by_images=round(near(b),3),other_series_out_of_order=f'{inv(top,a)} -> {inv(top,b)}',depth_out_of_order=f'{inv(dep,a)} -> {inv(dep,b)}',views_for_images=votes,area_mm2=' '.join(f'{x}:{ar[x]}' for x in a),most_alike=' '.join(f'{x}:{o}{top[x]}' for x in a)))
    refs=sorted(set(top.values())); w=max(load(s,x).shape[1] for x in a); w=max(w,max(load(o,x).shape[1] for x in refs)); f=min(1,2200/(w*max(len(a),len(refs)))); W=int(w*f)+8
    rr=[row([(s,x) for x in a],W,f,'Order by number'),row([(s,x) for x in b],W,f,'Order that the images suggest'),row([(o,x) for x in refs],W,f,'Most alike sections of the other series, by their number')]; M=max(x.shape[1] for x in rr); im=np.vstack([np.hstack([x,np.full((x.shape[0],M-x.shape[1],3),35,np.uint8)]) for x in rr]); im=np.vstack([im,np.full((34,M,3),35,np.uint8)]); L=int(10/P*f); y=im.shape[0]-10; cv2.rectangle(im,(8,y-5),(8+L,y),(255,255,255),-1); cv2.putText(im,'10 mm',(16+L,y),0,.6,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(f'{FIG}/order_{s}_{p}_{a[1]}.png',im)
r=pd.DataFrame(out); r.to_csv('../out/pose/order_flags.tsv',sep='\t',index=False); pd.set_option('display.width',250,'display.max_colwidth',90); print(r.T.to_string())
