"""Neuroglancer states for the check set; BASE = address under which atlas/out is served (local or private)."""
import json,glob,os,sys
B=sys.argv[1] if len(sys.argv)>1 else 'BASE'
for z in sorted(glob.glob('../out/view/*.ome.zarr')):
    b=os.path.basename(z)[:-9]; df='DF' in b; j=[f for f in glob.glob('../out/bids/sub-mr243/micr/*_dseg.json') if json.load(open(f))['Sources'][0].endswith('/'+b+'.jp2')]
    if not j: print('no labels yet',b); continue
    f=os.path.basename(j[0])[:-5]; sh=json.load(open(z+'/0/zarr.json'))['shape']; s=json.load(open(z+'/zarr.json'))['attributes']['ome']['multiscales'][0]['datasets'][0]['coordinateTransformations'][0]['scale'][1]*1e-6
    seg=lambda n,v,sel=.35:dict(type='segmentation',name=n,source=dict(url=f'zarr://{B}/bids/sub-mr243/micr/{f}.ome.zarr/labels/{n}/',transform=dict(outputDimensions=dict(y=[s,'m'],x=[s,'m']))),selectedAlpha=sel,notSelectedAlpha=sel,visible=v,hideSegmentZero=True)
    st=dict(dimensions=dict(x=[s,'m'],y=[s,'m']),position=[sh[2]/2,sh[1]/2],crossSectionScale=max(sh[2]/1900,sh[1]/1100),layout='xy',showAxisLines=False,layers=[dict(type='image',name=b,source=dict(url=f'zarr://{B}/view/{b}.ome.zarr/',transform=dict(outputDimensions={'c^':[1,''],'y':[s,'m'],'x':[s,'m']})),shader='#uicontrol float gain slider(min=1,max=12,default=%d)\nvoid main(){emitRGB(gain*vec3(toNormalized(getDataValue(0)),toNormalized(getDataValue(1)),toNormalized(getDataValue(2))));}'%(5 if df else 1)),seg('level-1',False),seg('level-2',False),seg('level-3',True),seg('level-6',False),seg('side',False)])
    json.dump(st,open(f'../out/view/{b}.json','w'),indent=1)
