"""Final table of the ten groups and the flags in sections.tsv (number order stays the default). python order_groups.py ../out; sections_in.py comes next"""
import sys; O=sys.argv[1]; sys.argv=sys.argv[:1]
import pandas as pd,numpy as np
from groups import *
p=pd.read_csv('../out/pose/p2_test.tsv',sep='\t'); d=pd.read_csv('../out/pose/d2_test.tsv',sep='\t'); d=d[d.contrast=='all']; PART={'F59/60':'H','F66':'C','N69':'C','N73/74':'B'}
V={'F50/51':('good','all views but the dark-field depth, where both lie at the same place'),'F54/55':('weak','smallest gain; bright field against Nissl speaks for the number order'),'F59/60':('strong','bright-field depth cannot tell'),'F66':('strong','before 65 is firm; before 64 only 0.5 mm in the template'),'N41/42':('strong','small step in the template, 0.75 mm'),'N43/44':('strong',''),
   'N45-47':('strong','the move of the three; inside the group the number order 45 46 47 now fits better; broad curves in the template'),'N51-55':('good','template cannot tell'),'N69':('strong',''),'N73/74':('weak','three sections only, nothing behind them; the template puts the medulla at a wrong level')}
NEW={'N45-47':'44 48 49 50 51 52 53 54 55 56 45 46 47 57'}; rows=[]
for n,s,a,b in G:
    f=lambda v,g:p[(p.group==n)&(p.view==v)&(p.grid==g)].gain.iloc[0]; x=lambda v:' / '.join(f'{f(v,g):+.3f}' for g in('s0.5','s0.25','s0.1')); t=lambda k:'; '.join(f'{q.D:+.2f} mm ({q.says})' for q in d[(d.group==n)&(d.kind==k)&(d.part==PART.get(n,'X'))].itertuples()); F=s=='F'
    rows.append(dict(group=n,series='FS' if F else 'nissl',by_number=' '.join(map(str,a)),by_images=NEW.get(n,' '.join(map(str,b))),FS_DF=x('DF' if F else 'F DF'),FS_BF=x('BF' if F else 'F BF'),nissl=x('N by DF') if F else x('N'),nissl_against_BF=x('N by BF') if F else '',template=('DF '+t('DF')+', BF '+t('BF')) if F else t('N'),verdict=V[n][0],note=V[n][1],picture='template_'+n.replace('/','-')+'.png'))
r=pd.DataFrame(rows); r.to_csv(O+'/order_groups.tsv',sep='\t',index=False); print(r.drop(columns=['note','picture']).to_string())
s=pd.read_csv(O+'/sections.tsv',sep='\t',keep_default_na=False)
for c in ('views_against_number','verdict'): s=s.drop(columns=c,errors='ignore')
mv={'F50/51':(50,51),'F54/55':(54,55),'F59/60':(59,60),'F66':(66,),'N41/42':(41,42),'N43/44':(43,44),'N45-47':(45,46,47),'N51-55':(51,52,55),'N69':(69,),'N73/74':(73,74)}; s.insert(8,'verdict','')
for n,k in mv.items():
    q=(s.series==('tracer' if n[0]=='F' else 'Nissl'))&s.section.isin(k)&(s.flag=='order'); assert q.sum()==len(k),n; s.loc[q,'verdict']=V[n][0]; s.loc[q,'picture']='template_'+n.replace('/','-')+'.png'
i=s[(s.series=='Nissl')&s.section.isin([46,47])&(s.flag=='order')].sort_values('section').index; s.loc[i,'order_by_images']=sorted(s.loc[i,'order_by_images'],key=int); s.to_csv(O+'/sections.tsv',sep='\t',index=False); print(s[s.flag!=''].to_string())
