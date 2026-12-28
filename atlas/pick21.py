"""Images for the pictures: six random sections (fixed seed) and all flagged ones. pick21.py sections.tsv"""
import sys,random,re,pandas as pd
from maps import images
t=pd.read_csv(sys.argv[1],sep='\t',dtype=str,keep_default_na=False); L=images(); at=lambda x:[i for i in L if ('Nissl' in i)==(x.series=='Nissl') and int(re.search(r'_s(\d+)',i)[1])==int(x.section)]
fl=[i for x in t[t.flag!=''].itertuples() for i in at(x)]; r=random.Random(20261227).sample([i for i in L if i not in fl],6); print(*r,*sorted(set(fl)))
