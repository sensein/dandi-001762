"""Table for Explore: adds position, main regions and certainty to sections.tsv. sections21.py STORE_FOLDER IN.tsv OUT.tsv"""
import sys,pandas as pd,re
import order_state as OS
NU,IG,ST_=OS.depths({g:'number' for g in OS.G}),OS.depths({g:'images' for g in OS.G}),OS.state()
S,I,Oo=sys.argv[1:4]; t=pd.read_csv(I,sep='\t',dtype=str,keep_default_na=False); r=pd.read_csv(S+'/regions_by_section.tsv',sep='\t'); r=r[r.atlas=='ARM']; q=pd.read_csv('../out/v2/pieces.tsv',sep='\t'); n=pd.read_csv('../out/maps/seg-ARM_dseg.tsv',sep='\t').set_index('index').plain_name
for i,x in t.iterrows():
    f=x.series!='Nissl'; hb=x.pieces=='H'; p=q[(q.series==('F' if f else 'N'))&(q.section==int(x.section))]; p=p[p.piece=='H'] if hb else p[p.piece!='H']
    t.loc[i,'position_mm']=f'{p.w.astype(float).mean():.2f}' if len(p) else 'n/a'; t.loc[i,'position_sd_mm']=f'{p.w_sd.astype(float).max():.2f}' if len(p) else 'n/a'
    a=r[(r.section==x.sample_id.replace('sample-','sample-'))|r.section.str.fullmatch(re.escape(x.sample_id)+'[ab]')]
    a=a.assign(n=[n.get(k) for k in a['index']]); a=a[(a['index']%1000>=162)&(a['index']>1000)&(a['index']%500>=0)] if False else a
    t.loc[i,'main_regions']='; '.join(a.groupby('n').area_mm2.sum().sort_values(ascending=False).head(5).index) or 'n/a'
    th=sorted(set(a[a.certainty.str.endswith('tested on this section')].tested_as)); tn=sorted(set(a[a.certainty.str.endswith('tested within 3 levels')].tested_as)-set(th)); t.loc[i,'certainty']=('no place in the template' if not len(a) else '; '.join(([f'tested here: {", ".join(th)}'] if th else [])+([f'tested within 3 levels: {", ".join(tn)}'] if tn else [])) or 'not tested')
    k=('F' if f else 'N',int(x.section)); g=OS.GROUP.get(k); t.loc[i,'order_used']=ST_[g] if g else 'number'; t.loc[i,'position_mm_by_images']=f'{IG[k][0]:.2f}' if k in IG and x.pieces!='H' or (k in IG and hb) else ''
    t.loc[i,'warning']='order in question: names may be off by one level or more' if g else ''
t.to_csv(Oo,sep='\t',index=False); print(t[['sample_id','order_by_images','position_mm','position_sd_mm','main_regions','certainty']].iloc[[0,40,41,60,80,110,140]].to_string()); print(t.certainty.str[:22].value_counts().to_string())
