"""Region tables, one for each atlas, names and numbers as in the atlas. HOMBA id only where the name is the same (small spelling differences allowed). -> ../out/maps/seg-<SET>_dseg.tsv"""
import re,csv,colorsys,pandas as pd
from maps import arm,d99,O,N21,WM,NA
H=pd.read_csv('../templates/bican/terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv'); norm=lambda s:re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip(); h={}
for i,n in zip(H.identifier,H['name']): h.setdefault(norm(n),i)
for i,n in zip(H.identifier,H['name']): h.setdefault(norm(re.sub(r'\(.*?\)','',str(n)).split('(')[0]),i)
SAME={'caudate':'caudate nucleus','accumbens':'nucleus accumbens','external globus pallidus':'external division of globus pallidus','globus pallidus external segment':'external division of globus pallidus','internal globus pallidus':'internal division of globus pallidus','globus pallidus internal segment':'internal division of globus pallidus','dorsal lateral geniculate':'lateral geniculate nucleus','v1':'primary visual cortex','area v1':'primary visual cortex'}
idof=lambda n:h.get(norm(n)) or h.get(norm(SAME.get(norm(n),'-'))) or 'n/a'
def color(group,i,groups): k=groups.index(group); r=colorsys.hls_to_rgb((k*.38197)%1,.42+.3*((i*.61803)%1),.55+.4*((i*.7548)%1)); return '#%02x%02x%02x'%tuple(int(255*x) for x in r)
def make():
    k,up=arm(); full=k.Full_Name; tr={i:p for i,p in up.items()}; gs=sorted({p[1]%1000%500+(p[1]//1000)*1000 for p in up.values()}); R=[]
    for i,p in sorted(tr.items()):
        n=full[i]; b=i-500 if i%1000>=500 else i; g=p[1]%1000%500+(p[1]//1000)*1000; s=re.sub(r'^[CS][LR]_','',n).replace('_',' ')
        R.append(dict(index=i,name=n,abbreviation=k.Abbreviation[i],plain_name=s,side='right' if i%1000>=500 else 'left',part='CHARM' if i<1000 else 'SARM',color=color(g,b,gs),**{f'level{l+1}':p[l] for l in range(6)},**{f'level{l+1}_name':full[p[l]] for l in range(6)},homba_id=idof(s)))
    A=pd.DataFrame(R); d=d99(); d['group']=d.group.where(d.group!='','no group in the atlas'); gs=sorted(d.group.unique())+list(range(40)); D=pd.DataFrame([dict(index=int(i),name=r['name'],abbreviation=r.abbr,group=r.group,subgroup=r.subgroup or 'n/a',color=color(r.group if r.group in d.group.unique() and r.group[:2]!='no' else int(i)%40,int(i),gs),homba_id=idof(r['name'])) for i,r in d.iterrows()])
    q=H[H.annotation_value.isin([112, 117, 121, 122, 123, 125, 126, 127, 129, 130, 132, 133, 134, 198, 360, 936, 1358, 2446])]; B=pd.DataFrame(dict(index=q.annotation_value.astype(int),name=q['name'],abbreviation=q.abbreviation,color=q.color_hex_triplet,homba_id=q.identifier))
    X=[dict(index=WM,name='white matter of the cerebrum',abbreviation='WM',color='#e6e6e6'),dict(index=NA,name='not assigned',abbreviation='NA',color='#5a5a5a')]
    return {s:pd.concat([t,pd.DataFrame(X if s!='HOMBA' else X[1:])]).fillna('n/a') for s,t in (('ARM',A),('D99',D),('HOMBA',B))}
if __name__=='__main__':
    for s,t in make().items(): t.to_csv(O+f'seg-{s}_dseg.tsv',sep='\t',index=False); print(s,len(t),'with HOMBA id',int((t.homba_id!='n/a').sum())); print(t.iloc[[0,1,len(t)//2]].to_string())
