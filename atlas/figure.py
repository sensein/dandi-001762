"""Pictures for people: slide with the published regions, title, legend, one sentence. figure.py out seg sample[,sample] "Title" "Sentence" [mirror]"""
import zarr,cv2,numpy as np,glob,sys,json,os,re,textwrap
from PIL import Image,ImageDraw,ImageFont
import matplotlib; F=os.path.join(os.path.dirname(matplotlib.__file__),'mpl-data/fonts/ttf/'); ft=lambda s,b=False:ImageFont.truetype(F+('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'),s)
out,seg,names,title,text=sys.argv[1:6]; B=os.environ.get('ATLAS_OUT','../out/bids'); P=[]; leg={}
os.environ.setdefault('STACK_DIR',os.path.abspath('../..')); sys.path.insert(0,'../../bids'); import make_bids as MB
OLD={p['name']:p['old'] for p in MB.plan()}; W0=760
for n in names.split(','):
    f=sorted(glob.glob(f'{B}/sub-MR243/micr/*{n}*seg-{seg}_dseg.ome.zarr'))[0]; j=json.load(open(f.replace('.ome.zarr','.json'))); im=os.path.basename(j['Sources'][0])[:-9]; b=os.path.basename(OLD[im])[:-4]
    g=zarr.open_group(f,mode='r')['labels/regions']; a=g['0'][:]; m=dict(g.attrs['ome'])['image-label']; s=cv2.imread(f'../reduced/r64/{b}.png'); s=np.clip(255*(s/np.percentile(s,99.7))**.6,0,255).astype(np.uint8) if 'DF' in b else s; h,w=a.shape; y,x=np.mgrid[0:h//2,0:w//2].astype(np.float32); s=cv2.remap(s,x+31.5/64-0.0,y+31.5/64-0.0,1,borderMode=cv2.BORDER_REPLICATE); A=a[:h//2*2:2,:w//2*2:2]; c=np.zeros((10001,3),np.uint8)
    for q,p in zip(m['colors'],m['properties']): c[q['label-value']]=q['rgba'][2::-1]; leg[p['name']]=tuple(q['rgba'][:3])
    k=A>0; al=np.where(A==9999,.62,.42)[...,None]; o=np.where(k[...,None],(1-al)*s+al*c[A],s).astype(np.uint8); e=np.zeros(A.shape,bool); e[1:]|=A[1:]!=A[:-1]; e[:,1:]|=A[:,1:]!=A[:,:-1]; o[e&k]=c[A][e&k]//2; o=o[:,::-1]; o=cv2.resize(o,(W0,int(W0*o.shape[0]/o.shape[1])),interpolation=cv2.INTER_AREA)[...,::-1]; st='Nissl' if 'nissl' in im else 'tracer, '+('dark field' if im.endswith('DF') else 'bright field'); P.append((o,f"Section {im.split('sample-')[1].split('_')[0]} ({st})",f"{j['AssignedPercent']} % of the tissue has a region"))
cols=2 if len(P)>1 else 1; rows=[P[i:i+cols] for i in range(0,len(P),cols)]; H=[max(q[0].shape[0] for q in r)+44 for r in rows]; WT=cols*(W0+16)+330; tl=textwrap.wrap(text,int(WT/10.5)); top=56+24*len(tl)+10; C=Image.new('RGB',(WT,top+sum(H)+10),'white'); D=ImageDraw.Draw(C); D.text((12,10),title,font=ft(26,True),fill='black'); [D.text((12,52+24*i),l,font=ft(17),fill='#222') for i,l in enumerate(tl)]; y=top
for r,hh in zip(rows,H):
    for i,(o,t,u) in enumerate(r): C.paste(Image.fromarray(o),(8+i*(W0+16),y+40)); D.text((12+i*(W0+16),y),t,font=ft(17,True),fill='black'); D.text((12+i*(W0+16),y+20),u+'; subject left on the left',font=ft(13),fill='#444')
    y+=hh
x=cols*(W0+16)+20; y=top+36; D.text((x,y-28),'Region',font=ft(17,True),fill='black')
for n,c in leg.items():
    D.rectangle((x,y,x+22,y+16),fill=c,outline='black'); 
    for i,l in enumerate(textwrap.wrap(n,30)): D.text((x+30,y-1+17*i),l,font=ft(14),fill='black')
    y+=24+17*(len(textwrap.wrap(n,30))-1)
C.save(out)
