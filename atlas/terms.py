"""Region table for CHARM + SARM (index, name, abbreviation, level, parents, color) with HOMBA and UBERON ids where the NAME matches exactly (label or exact synonym). Generic names only are sent to the public ontology service (EBI OLS4)."""
import csv,re,json,urllib.request,urllib.parse,colorsys,pandas as pd,concurrent.futures as cf
N='../templates/nmt/NMT_v2.0_sym/'; R={}
for at,off in(('CHARM',0),('SARM',1000)):
    for r in csv.reader(open(f'{N}tables_{at}/{at}_key_table.csv')):
        if not re.match(r'\d+:',r[0]): continue
        ids=[]
        for l,c in enumerate(r[:6]):
            i,nm,ab=re.match(r'(\d+): (.+) \((.+)\)$',c.strip()).groups(); ids.append(int(i)+off); e=R.setdefault(int(i)+off,dict(index=int(i)+off,atlas=at,atlas_index=int(i),name=nm.replace('_',' '),abbreviation=ab,first_level=l+1,last_level=l+1)); e['last_level']=max(e['last_level'],l+1); e['first_level']=min(e['first_level'],l+1)
            for k in range(l): e[f'level{k+1}']=ids[k]
            for k in range(l,6): e.setdefault(f'level{k+1}',None)
            e[f'level{l+1}']=int(i)+off
H=pd.read_csv('../templates/bican/terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv'); norm=lambda s:re.sub(r'[^a-z0-9]+',' ',s.lower()).strip(); h={}
for i,n in zip(H.identifier,H['name']): h.setdefault(norm(str(n)),i)
hand={'caudate':'caudate nucleus','pallidum':'globus pallidus' ,'accumbens':'nucleus accumbens','amygdala':'amygdala','dorsal lateral geniculate':'dorsal lateral geniculate nucleus','medial geniculate':'medial geniculate body','external globus pallidus':'lateral globus pallidus','internal globus pallidus':'medial globus pallidus','hippocampus':"Ammon's horn",'habenula':'habenula','cerebellum':'cerebellum','reticular thalamus':'thalamic reticular nucleus','mediodorsal thalamus':'mediodorsal nucleus of thalamus','pulvinar thalamus':'pulvinar nucleus','mesencephalon':'midbrain','myelencephalon':'medulla oblongata','medulla':'medulla oblongata','pons':'pons'}
hand.pop('hippocampus'); hand.pop('pallidum')
def ols(n):
    q=hand.get(n.lower(),n); u='https://www.ebi.ac.uk/ols4/api/search?'+urllib.parse.urlencode(dict(q=q,ontology='uberon',exact='true',queryFields='label,synonym',fieldList='obo_id,label,synonym',rows=5))
    try: d=json.load(urllib.request.urlopen(u,timeout=30))['response']['docs']
    except Exception: return n,None,None
    for x in d:
        if norm(x['label'])==norm(q): return n,x['obo_id'],x['label']
    for x in d:
        if x['obo_id'].startswith('UBERON') and norm(q) in [norm(s) for s in x.get('synonym',[])]: return n,x['obo_id'],x['label']
    return n,None,None
with cf.ThreadPoolExecutor(6) as p: U={n:(a,b) for n,a,b in p.map(ols,sorted({e['name'] for e in R.values()}))}
# colors: hue by level-2 parent, lightness by finer id: neighbors stay apart
top=sorted({e['level2'] or e['level1'] for e in R.values()})
for e in R.values():
    k=top.index(e['level2'] or e['level1']); s=(e['index']*0.61803)%1; r,g,b=colorsys.hls_to_rgb((k*0.38197)%1,.42+.3*s,.55+.4*((e['index']*.7548)%1)); e['color']='#%02x%02x%02x'%tuple(int(255*x) for x in(r,g,b))
    n=norm(e['name']); e['homba_id']=h.get(n) or h.get(norm(hand.get(e['name'].lower(),'')) or '-') or 'n/a'; a,b=U[e['name']]; q=norm(hand.get(e['name'].lower(),e['name'])); bad=norm(e['name'])=='ventral thalamus'   # SARM: ventral nuclei; UBERON/HOMBA: prethalamus
    ok=bool(a) and norm(b)==q and not bad; e['uberon_id'],e['uberon_label']=(a,b) if ok else ('n/a','n/a'); e['uberon_candidate']=f'{a} {b}' if a and not ok and not bad else 'n/a'
    if bad: e['homba_id']='n/a'
d=pd.DataFrame(sorted(R.values(),key=lambda e:e['index'])); c=['index','name','abbreviation','color','atlas','atlas_index','first_level','last_level']+[f'level{i}' for i in range(1,7)]+['homba_id','uberon_id','uberon_label','uberon_candidate']; d=d[c]
for i in range(1,7): d[f'level{i}']=d[f'level{i}'].astype('Int64')
d.to_csv('../out/regions.tsv',sep='\t',index=False,na_rep='n/a'); print(len(d),'regions; HOMBA',(d.homba_id!='n/a').sum(),'UBERON',(d.uberon_id!='n/a').sum()); print(d[d.first_level<=3][['index','name','homba_id','uberon_id','uberon_label']].to_string())
