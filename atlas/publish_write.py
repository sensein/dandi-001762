"""Writes the derivative dataset: names from bids/make_bids.py of sensein/dandi-001762 (folder in $BIDS_TOOLS), tables, README."""
import os,sys,json,numpy as np,pandas as pd,nibabel as nib,subprocess
os.environ.setdefault('STACK_DIR',os.path.abspath('../..')); sys.path.insert(0,os.environ.get('BIDS_TOOLS','../../bids')); import make_bids as MB
from config import *
from config import _H,_U
import publish as PB
OUT=os.environ.get('ATLAS_OUT','../out/bids'); VER='0.2.0'; NAME={p['old']:p for p in MB.plan()}; F,ST,NA=PB.F,PB.ST,PB.NA
NOTE='Region maps from public atlases, placed by automatic registration. No person drew or checked these regions.'
def stem(slide):
    p=NAME[slide]; n=p['name']; mode=p['mode']; n=n[:-3]
    return n.replace('_stain-FS',f'_acq-{mode}_stain-FS') if p['kind']=='FS' else n
CS={3001:('cerebral cortex','Cx','#8fb3d9','HOMBA:10159'),2001:('cerebral white matter','WM','#e6e6e6',None),246:('primary visual cortex','V1','#ffb347','HOMBA:10269'),1045:('caudate nucleus','Ca','#ff6b9a','HOMBA:10334'),1048:('putamen','Pu','#9ba2ff','HOMBA:10338'),1056:('external division of globus pallidus','GPe','#53db33','HOMBA:10343'),1057:('internal division of globus pallidus','GPi','#a7db33','HOMBA:10344'),1091:('subthalamic nucleus','STH','#907991','HOMBA:10466'),1199:('substantia nigra','SN','#89522a','HOMBA:12251'),1105:('thalamus','THM','#c43a31','HOMBA:10390'),1151:('lateral geniculate nucleus (dorsal)','LG','#62f9df','HOMBA:10429'),1012:('hippocampus','Hip','#e6194b','HOMBA:AA30093'),1016:('amygdaloid complex','AMY','#bdce4f','HOMBA:10361'),4001:('cerebellum','CB','#b74d2e','HOMBA:10656'),4002:('brainstem','BSt','#6fa08b',None),NA:('not assigned','NA','#5a5a5a',None)}
UB=dict(_U); UB.update({'HOMBA:10269':'UBERON:0002436','HOMBA:10343':'UBERON:0002476'}); SRC={3001:'CHARM and gray matter seen in the image',2001:'NMT v2 tissue classes and white matter seen in the image',246:'CHARM area V1'}
TN={1045:'caudate',1048:'putamen',1056:'pallidum',1057:'GPi',1091:'STN',1199:'SN',1105:'thalamus',1151:'LGN',1012:'hippocampus',1016:'amygdala'}
HB={}
for v in sorted({HOUT[k] for k in HOMBAV}|{HV[h] for h,_ in TO_HOMBA.values()}): i=_H.index[_H.annotation_value==v][0]; HB[v]=(_H['name'][i],_H.abbreviation[i],_H.color_hex_triplet[i],i)
HB[2001]=('cerebral white matter (no HOMBA term used)','WM','#e6e6e6',None); HB[NA]=('not assigned','NA','#5a5a5a',None)
def write(slide):
    cache=f"../out/pubres/{NAME[slide]['name']}.json"          # finished images are not made again; empty the folder after a change
    if os.path.exists(cache): return slide,json.load(open(cache))
    s,r=PB.one(slide)
    if r is None: return s,None
    b=stem(slide); d=OUT+'/sub-MR243/micr'; os.makedirs(d,exist_ok=True); ap=(F*r['px']/1e3)**2; r['B'][(r['A']==2001)]=2001; px=[r['px']]*2; res=dict(slide=slide,base=b,pieces=r['info'])
    for seg,a,T in(('CHARMSARM',r['A'],CS),('HOMBA',r['B'],HB)):
        n=f'{b}_seg-{seg}_dseg'; PB.store(f'{d}/{n}.ome.zarr',dict(regions=a,side=r['side']),r['px'],n,{k:v[2] for k,v in T.items()},{k:v[0] for k,v in T.items()},NOTE)
        js=dict(Description=NOTE,SpatialReference='The image itself: label pixel (i, j) covers image pixels 32 i to 32 i + 31',PixelSize=[F*r['px']]*2,PixelSizeUnits='um',Sources=[f"bids::../../rawbids/sub-MR243/micr/{NAME[slide]['name']}.ome.zarr"],Template='LINC macaque template (DANDI:001372)',Atlas={'CHARMSARM':'CHARM and SARM in NMT v2.0 symmetric','HOMBA':'HOMBA basal ganglia on Mac25Rhesus (Allen Institute, 2025); names and ids from HOMBA for the other regions'}[seg],ManualDrawing=False,CheckedByPerson=False,Pieces=r['info'],AssignedPercent=round(100*float(((a>0)&(a!=NA)).sum()/max(1,(a>0).sum())),1)); json.dump(js,open(f'{d}/{n}.json','w'),indent=1); res['assigned_'+seg]=js['AssignedPercent']
        k=a.astype(np.int64)*4+r['side']; u,c=np.unique(k[a>0],return_counts=True); pd.DataFrame([dict(index=int(j//4),name=T[int(j//4)][0],side={1:'left',2:'right'}.get(int(j%4),'n/a'),area_mm2=round(n_*ap,3)) for j,n_ in zip(u,c)]).to_csv(f'{d}/{b}_seg-{seg}_desc-area_stats.tsv',sep='\t',index=False); res['ids_'+seg]=sorted({int(j//4) for j in u})
    P=np.moveaxis(r['PT'],0,-1).transpose(1,0,2)[:,:,None,None,:].astype(np.float32); af=np.diag([ST*F*r['px']/1e3]*2+[1,1]); af[0,3]=af[1,3]=(F-1)/2*r['px']/1e3; im=nib.Nifti1Image(P,af); im.header.set_intent('vector'); nib.save(im,f'{d}/{b}_from-image_to-LINCtemplate_mode-points_xfm.nii.gz')
    json.dump(dict(Description='Template point (x right, y front, z up, mm) for points of the image. NaN where no region is assigned.',Axes='voxel (i, j) sits at image position (x to the right, y down) in mm given by the affine',Accuracy='See README.md',Sources=js['Sources'],Type='point map, 3 numbers per voxel'),open(f'{d}/{b}_from-image_to-LINCtemplate_mode-points_xfm.json','w'),indent=1)
    os.makedirs('../out/pubres',exist_ok=True)
    if FULL: 
        import zarr; o=FULL+f'/{b}_full.zarr'; z=zarr.create_array(o,shape=r['full'].shape,chunks=(512,512),shards=tuple(int(np.ceil(x/512)*512) for x in r['full'].shape),dtype='uint16',overwrite=True); z[:]=r['full']
    json.dump(res,open(cache,'w'))
    return s,res
FULL=os.environ.get('ATLAS_FULL','../out/full'); os.makedirs(FULL,exist_ok=True)
def table(T,seg,path):
    R=[]
    for k,(n,ab,c,h) in T.items():
        if k==NA: src,t='',None
        elif seg=='HOMBA' and k in{HOUT[q] for q in HOMBAV}: src='HOMBA map on Mac25Rhesus'; t=TESTS['HOMBA'].get({120:'caudate',124:'putamen',132:'pallidum',133:'GPi',198:'STN',360:'SN'}[k])
        else:
            q=k if seg!='HOMBA' else next((a for a,(i,_) in TO_HOMBA.items() if HV[i]==k),k); src=SRC.get(q,'SARM' if q not in(4001,4002) else 'SARM; whole pieces by what the section shows'); t=TESTS['SARM/CHARM'].get(TN.get(q))
            if q==246: t=dict(outlines=TESTS['V1']['calcarine']['n'],border_median_mm=TESTS['V1']['calcarine']['median_mm'],border_worst_mm=None,sections='Nissl 45, 46, 47, 50, 53, 57')
        R.append(dict(index=k,name=n,abbreviation=ab,color=c,homba_id=h,uberon_id=UB.get(h) if h else ('UBERON:0002437' if k==2001 else 'UBERON:0002298' if k==4002 else None),border_source=src or None,tested_with=None if not t else ('border points in the Nissl layers' if k in(246,HV['HOMBA:10269']) else 'outlines by eye'),n_tests=t and t['outlines'],border_median_mm=t and t['border_median_mm'],border_worst_mm=t and t.get('border_worst_mm'),test_sections=t and t.get('sections')))
    d=pd.DataFrame(R); d['n_tests']=d.n_tests.astype('Int64'); d.to_csv(path,sep='\t',index=False,na_rep='n/a'); return d
def finish(R,left,trial=False):
    used={s:set().union(*[r['ids_'+s] for _,r in R]) for s in('CHARMSARM','HOMBA')}
    for s,T in(('CHARMSARM',CS),('HOMBA',HB)): table({k:v for k,v in T.items() if k in used[s]},s,f'{OUT}/seg-{s}_dseg.tsv')
    IMG={r['slide']:r for _,r in R}; O=[]
    for sl,r in IMG.items():
        for p in r['pieces']: O.append(dict(slide=sl,filename=f"sub-MR243/micr/{NAME[sl]['name']}.ome.zarr",piece=p['piece'],cutting_level=p['cutting_level'],depth_mm=p['depth_mm'],depth_sd_mm=p['depth_sd_mm'],tilt_deg=21.0,tilt_sd_deg=3.0,outline_dice=p['outline_dice'],gray_white_agreement=p['gray_white_agreement'],damaged=p['damaged'],names_beyond_tissue=p['names_allowed'],assigned_percent_CHARMSARM=r['assigned_CHARMSARM'],assigned_percent_HOMBA=r['assigned_HOMBA']))
    pd.DataFrame(O).sort_values(['cutting_level','slide','piece']).to_csv(OUT+'/stack.tsv',sep='\t',index=False,na_rep='n/a'); pd.DataFrame(dict(slide=left)).to_csv('../out/left_out_v2.tsv',sep='\t',index=False)
    print(len(R),'images,',len(left),'without a map'); print({s:{k:sum(k in r['ids_'+s] for _,r in R) for k in sorted(used[s])} for s in used})
