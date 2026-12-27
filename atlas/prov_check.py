"""Checks prov/ files against the BEP028 draft: each object against the draft schema (no extra keys), ids, and one graph built with the draft's context. prov_check.py DATASET SCHEMA.json CONTEXT.json"""
# rdflib's own JSON-LD reader finds nothing with the draft's context, so pyld reads it
import json,sys,re; from pathlib import Path
import jsonschema,rdflib; from pyld import jsonld
D=Path(sys.argv[1]); M=json.loads(Path(sys.argv[2]).read_text())['objects']['metadata']; ctx=json.loads(Path(sys.argv[3]).read_text()); bad=0
def fix(o):
    if isinstance(o,dict):
        if 'level' in o and isinstance(o['level'],dict): o.pop('level')
        if isinstance(o.get('properties'),dict): o['additionalProperties']=False
        if o.get('format') in('uri',): o['pattern']=r'^[A-Za-z][A-Za-z0-9+.-]*:\S+$'
        if o.get('format')=='datetime': o['pattern']=r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z?$'
        [fix(v) for v in o.values()]
    elif isinstance(o,list): [fix(v) for v in o]
    return o
rec={}; key={'Activities':'Activities','Software':'Software','Environments':'Environments','Files':'Files','Datasets':'Datasets','prov:Entity':'ProvEntity'}
for f in sorted((D/'prov').rglob('*.json')):
    for k,v in json.loads(f.read_text()).items():
        if k not in key: print('key not in the draft',f.name,k); bad+=1; continue
        S=fix(json.loads(json.dumps(M[key[k]])))
        for e in jsonschema.Draft202012Validator(S).iter_errors(v): print(f.name,k,list(e.path),e.message[:160]); bad+=1
        rec.setdefault(k,[]).extend(v)
ids=[o['Id'] for v in rec.values() for o in v]; dup={i for i in ids if ids.count(i)>1}; bad+=len(dup); print('ids',len(ids),'twice',dup)
links={o.get('Id'):[*o.get('Used',[]),*o.get('AssociatedWith',[]),*o.get('GeneratedBy',[]),*o.get('ActedOnBehalfOf',[])] for v in rec.values() for o in v}
DL=json.loads((D/'dataset_description.json').read_text()).get('DatasetLinks',{})
for a,l in links.items():
    for x in l:
        m=re.match(r'bids:([^:]*):',x)
        if x not in ids and not (m and m[1] in DL and x[m.end():]): print('link without an object',a,x); bad+=1
        if m and m[1] and m[1] not in DL: print('no DatasetLinks for',x); bad+=1
side=list(D.glob('sub-*/**/*.json')); files=[]
for f in side:
    if any(p.name.endswith('.ome.zarr') for p in f.parents): continue
    j=json.loads(f.read_text()); 
    for x in j.get('GeneratedBy',[])+j.get('SidecarGeneratedBy',[]):
        if x not in ids: print('sidecar: unknown activity',x); bad+=1
    b='bids::'+str(f.relative_to(D)); files.append(dict(Id=b.replace('.json','.ome.zarr'),Label=f.stem,GeneratedBy=j['GeneratedBy'])); files.append(dict(Id=b,Label=f.name,GeneratedBy=j['SidecarGeneratedBy']))
rec['Files']=rec.get('Files',[])+files; g=rdflib.Graph(); g.parse(data=jsonld.to_rdf({**ctx,'Records':rec},{'format':'application/n-quads'}),format='nt'); P=rdflib.Namespace('http://www.w3.org/ns/prov#')
print(len(g),'triples;',{str(t).split('#')[1]:len(list(g.subjects(rdflib.RDF.type,t))) for t in (P.Activity,P.Agent,P.Entity,P.Collection)})
start=rdflib.URIRef(files[0]['Id']); seen=set(); todo=[start]
while todo:
    n=todo.pop()
    if n in seen: continue
    seen.add(n); todo+=[o for p in(P.wasGeneratedBy,P.used) for o in g.objects(n,p)]
acts={s for s in g.subjects(rdflib.RDF.type,P.Activity)}; print('from the store back: reaches',len(seen),'nodes,',len(acts&seen),'of',len(acts),'activities;','sources:',sum(1 for n in seen if (n,P.wasGeneratedBy,None) not in g and n not in acts))
allk={k for v in rec.values() for o in v for k in o}|{k for v in rec.values() for o in v for c in o.get('Checksum',[]) for k in c}; print('keys that the draft context does not know, so they are lost in the graph:',sorted(allk-set(ctx['@context'])))
bad+=len(acts-seen); print('problems',bad); sys.exit(bad>0)
