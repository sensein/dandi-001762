"""Region tables for the published maps, with the test behind every name. HOMBA terms, colors and curated UBERON links come from the HOMBA files of BICAN."""
import pandas as pd,numpy as np,re
B='../templates/bican/'
def homba():
    t=pd.read_csv(B+'terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv').set_index('identifier'); ub={}; cur=None
    for l in open(B+'ontology/homba-base.obo'):
        if l.startswith('id: '): cur=l[4:].strip()
        elif l.startswith('is_a: UBERON') and cur: ub[cur]=l.split()[1]
    return t,ub
NA=9999     # tissue whose region is not assigned
# value -> (name, abbreviation, HOMBA id or None, atlas source, members in the finest volume COMB (SARM + 1000), HOMBA volume values)
REG={3001:('cerebral cortex','Cx','HOMBA:10159','CHARM level 1, all areas'),2001:('cerebral white matter','WM',None,'NMT v2 tissue classes'),
246:('primary visual cortex (V1)','V1',None,'CHARM 246'),1045:('caudate nucleus','Cd','HOMBA:10334','SARM 45'),1048:('putamen','Pu','HOMBA:10338','SARM 48'),1056:('external globus pallidus','EGP',None,'SARM 56'),1057:('internal globus pallidus','IGP',None,'SARM 57'),1055:('globus pallidus','GP',None,'SARM 55'),
1091:('subthalamic nucleus','STh',None,'SARM 91'),1199:('substantia nigra','SN',None,'SARM 199'),1105:('thalamus','Thal','HOMBA:10390','SARM 105'),1151:('dorsal lateral geniculate nucleus','DLG',None,'SARM 151'),1012:('hippocampus','Hi',None,'SARM 12'),1016:('amygdala','Amy',None,'SARM 16'),4001:('cerebellum','Cb',None,'SARM, cerebellum'),4002:('brainstem','BSt',None,'SARM, midbrain, pons and medulla')}
if __name__=='__main__':
    t,ub=homba(); q=lambda s:t[t['name'].str.contains(s,case=False,regex=True)][['name','abbreviation','annotation_value','color_hex_triplet']]
    for s in('^caudate nucleus','^putamen','^globus pallidus','division of globus pallidus','^subthalamic nucleus','^substantia nigra$','^thalamus','lateral geniculate','^hippocamp','amygdaloid complex','^cerebellum','brainstem','^cerebral cortex','primary visual|striate','white matter of telenc|cerebral white|white matter of forebrain'): print(s); print(q(s).assign(u=[ub.get(i) for i in q(s).index]).head(6).to_string(header=False))
