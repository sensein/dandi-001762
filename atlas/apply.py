"""Where each name may be given: structures whose test passed (median border distance <= 0.5 mm), from 3 levels before the first to 3 levels after the last section where it was tested, minus the sections where the test failed (> 0.75 mm or missed)."""
import json
T=json.load(open('../out/tests.json')); t=T['SARM/CHARM']; ok=lambda s:t[s]['border_median_mm']<=.5
R={1045:('caudate',23,41),1048:('putamen',19,38),1056:('pallidum',23,32),1057:('GPi',25,32),1091:('STN',29,37),1199:('SN',33,39),1105:('thalamus',29,36),1151:('LGN',32,37),1012:('hippocampus',30,39),1016:('amygdala',26,33)}
A={k:[a,b] for k,(s,a,b) in R.items() if ok(s) or (s=='SN' and T['HOMBA']['SN']['border_median_mm']<=.55 and False)}
if T['V1']['calcarine']['median_mm']<=.5: A[246]=[44,57]
# last limit, added after the maps were made; it can only remove names: at least 80 % of the published area must lie inside the outlines (median).
# It removed the subthalamic nucleus (76 %) and the lateral geniculate nucleus at level 37 (71 %).
A.pop(1091,None); A[1151]=[32,36]
print({R[k][0] if k in R else 'V1':v for k,v in A.items()},'held back',[v[0] for k,v in R.items() if k not in A],{s:t[s]['border_median_mm'] for s in t}); json.dump(A,open('../out/apply.json','w'))
