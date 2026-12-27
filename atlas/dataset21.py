"""Everything of the label dataset except the store itself: tables, texts, sidecar, provenance (BEP028 draft). dataset21.py OUT STORE_FOLDER TIMES.json COMMIT
COMMIT = full commit of this repository; the files name it as the version of the scripts.
Also gives store21.py the entries for the images of each section (images()), the order groups (order_groups()) and the label sets."""
import json,re,sys,os,hashlib,importlib.metadata as im,pandas as pd; from pathlib import Path
import order_state as OS, regions21
T_=os.environ.get('PUBLISHED','../published/'); RAW='rawbids/'; NAME='sub-MR243_desc-labels_dseg'
DRAFT='404588085e38f83bac9fb758be9fab8978cbef57'
STATUS='made by software, not checked by a person'
LINKS={'raw':'../../rawbids/','bfdf':'../bfdf/','linc':'https://dandiarchive.org/dandiset/001372/draft'}
NMT='https://afni.nimh.nih.gov/pub/dist/atlases/macaque/nmt/NMT_v2.1_sym.tgz'; D99='https://afni.nimh.nih.gov/pub/dist/atlases/macaque/D99_Saleem/D99_v2.0_dist.tgz'; AI='https://allen-atlas-assets.s3.us-west-2.amazonaws.com/'
MACT=AI+'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz'; MACA=AI+'annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/annotations_compressed_160.nii.gz'; TERM=AI+'terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv'
OBO='https://github.com/brain-bican/harmonized_ontology_of_mammalian_brain_anatomy_ontology/releases/download/v2026-04-28/homba-base.obo'
SHA={NMT:'35c8770f050403a8e77416521116131fddeead82c732f929fd70e1b0f0ddb51c',D99:'3ae655acc0d33a155dad5cfa3383f65beec31a2b3386b397f3b1d40bf654f9a0'}
B='../templates/bican/'; LOCAL={MACT:B+'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz',MACA:B+'annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/annotations_compressed_160.nii.gz',TERM:B+'terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv',OBO:B+'ontology/homba-base.obo'}
TEMPLATE=dict(name='LINC macaque template',version='DANDI:001372, draft of December 2026')
SETS=dict(ARM=dict(title='CHARM 6 and SARM 6',atlas='CHARM and SARM, level 6',version='NMT v2.1 symmetric package',terms='AFNI states no license'),
 D99=dict(title='D99 v2',atlas='D99',version='2.0',terms='No license stated. AFNI asks to cite Saleem et al. 2021 and not to modify the labels. Names and numbers are unchanged.'),
 HOMBA=dict(title='HOMBA basal ganglia',atlas='HOMBA, basal ganglia only',version='2025',terms='CC-BY-4.0'))
CS=json.load(open(T_+'raw_checksums.json')); SC=pd.read_csv(T_+'scans.tsv',sep='\t'); OLD={RAW+'sub-MR243/'+f:s.split('/')[-1][:-4] for f,s in zip(SC.filename,SC.source_file)}; NEW={v:k for k,v in OLD.items()}
uri=lambda p:'bids:raw:'+p[len(RAW):]
def images(sections):
    """[(group, image it was made on, [(bright-field system, old name)])] -> group -> (images with a place, all images with checksum); images of a section that fit no group are returned under None"""
    o={}; used=set()
    for g,img,bf in sections:
        a=[dict(path=uri(NEW[img]),space='section')]+[dict(path=uri(NEW[b]),space=s) for s,b in bf]; o[g]=[a,{x['path']:CS[RAW+x['path'][9:]] for x in a}]; used|=set(o[g][1])
    rest={}
    for p in CS:
        if uri(p) in used: continue
        s=re.search(r'sample-(c\d+s\d+)',p)[1]; g=[k for k in o if re.fullmatch('sample-'+s+'[ab]?',k)]
        for k in g: o[k][1][uri(p)]=CS[p]      # pieces of tracer 73 fit neither half with certainty: in both, without a place
        if len(g)!=1: rest[uri(p)]=g
    return o,rest
SAY={'strong':'Most signs point to it.','good':'Several signs point to it.','weak':'The signs are weak.'}
def order_groups():
    t=pd.read_csv('../out/order_groups.tsv',sep='\t'); o={}
    for r in t.itertuples():
        g=r.group; s,a,b=OS.G[g]; by=r.by_images.split(); 
        txt=('The images suggest that 45, 46 and 47 lie further back, between 56 and 57. ' if g=='N45-47' else 'The images suggest the order '+', '.join(by)+'. ')+SAY[r.verdict]
        o[g]=dict(series='tracer' if s=='F' else 'Nissl',sections=sorted(a),text=txt)
    return o
def tables():
    R=regions21.make(); ub={}; cur=None
    for l in open(LOCAL[OBO]):
        if l.startswith('id: '): cur=l[4:].strip()
        elif l.startswith('intersection_of: UBERON'): ub[cur]=l.split()[1]
    TR=r'capsule|commissure|optic_tract|fornix'
    def mA(r):
        if r['index']>=9998: return 2 if r['index']==9998 else 'n/a'
        if r['part']=='CHARM': return 8
        if 'cerebellum' in r.level2_name: return 11
        if re.search('midbrain|pons|medulla',r.level2_name): return 10
        return 'n/a' if re.search(TR,r['name'],re.I) else 9
    dg={'Basal forebrain':9,'Basal ganglia':9,'Bed nucleus of stria terminalis':9,'Hypothalamus':9,'Thalamus':9,'Brainstem':10,'Cerebellum':11,'Fiber bundle':2}
    for s,t in R.items():
        t=t.copy(); t['mapping']=[mA(r) for _,r in t.iterrows()] if s=='ARM' else [2 if i==9998 else dg.get(g,'n/a') for i,g in zip(t['index'],t.group)] if s=='D99' else ['n/a' if i==9999 else 10 if i in(360,1358) else 9 for i in t['index']]
        if s=='HOMBA': t['uberon_id']=[ub.get(i,'n/a') for i in t.homba_id]
        else: t=t.drop(columns='homba_id')
        c=['index','name','abbreviation','color','mapping']; R[s]=t[c+[x for x in t if x not in c]]
    return R
# ---------------------------------------------------------------- provenance, BEP028 draft
def uid(label,d): return f"bids::prov#{label}-{hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:8]}"
def prov(times,commit):
    ver=im.version; mine='commit '+commit
    env=dict(Label='Rocky Linux 8.10 with Python 3.12.13',OperatingSystem='Rocky Linux 8.10',Dependencies={k:ver(k) for k in('antspyx','joblib','numpy','opencv-python-headless','pandas','scikit-image','scipy','torch','zarr') if any(d.metadata['Name'].lower()==k for d in im.distributions())}); E=[dict(Id=uid('python',env),**env)]
    s0=dict(Label='dandi-001762, folder atlas',Version=mine,AlternativeIdentifier=['https://github.com/sensein/dandi-001762']); us=uid('dandi-001762',s0); S=[dict(Id=us,**s0)]
    s1=dict(Label='ANTsPy',Version=ver('antspyx'),AlternativeIdentifier=['https://github.com/ANTsX/ANTsPy'],ActedOnBehalfOf=[us]); S.append(dict(Id=uid('antspy',s1),**s1)); an=S[-1]['Id']
    s2=dict(Label='PyTorch',Version=ver('torch'),AlternativeIdentifier=['https://github.com/pytorch/pytorch'],ActedOnBehalfOf=[us]); S.append(dict(Id=uid('pytorch',s2),**s2)); pt=S[-1]['Id']
    F=[]
    for u,l in((NMT,'NMT v2.1 symmetric with CHARM and SARM'),(D99,'D99 v2.0: atlas and its template'),(MACT,'Mac25Rhesus template, 0.16 mm'),(MACA,'HOMBA basal ganglia on Mac25Rhesus, 0.16 mm'),(TERM,'HOMBA terms, 2025'),(OBO,'HOMBA ontology with links to UBERON, release 2026-04-28')):
        F.append(dict(Id=u,Label=l,Checksum=[dict(ChecksumAlgorithm='spdx:checksumAlgorithm_sha256',ChecksumValue=SHA.get(u) or hashlib.sha256(open(LOCAL[u],'rb').read()).hexdigest())]))
    X='bids:linc:derivatives/template/'; T2=X+'anat/template_res-250um_desc-MSME_T2w.nii.gz'; XF=X+'xfms/template_from-NMT2sym_to-template_xfm.nii.gz'; FAs=[X+'dwi/template_res-250um_desc-DTI_FA.nii.gz',X+'dwi/template_res-250um_desc-SANDI_frac1.nii.gz',X+'labels/template_res-250um_desc-brain_mask.nii.gz',X+'labels/template_res-250um_desc-regions_dseg.nii.gz']
    ent=[]; 
    def out(key,label,act): d=dict(Label=label,GeneratedBy=[act]); i=uid('entity',d); ent.append(dict(Id=i,**d)); return i
    A=[]; e=E[0]['Id']
    def act(key,label,cmd,desc,soft,used,**k):
        d=dict(Label=label,Command=cmd,Description=desc,AssociatedWith=soft,Used=used+[e],**{a:times[key][b] for a,b in(('StartedAtTime','start'),('EndedAtTime','end')) if times.get(key,{}).get(b)}); i=uid(key,d); A.append(dict(Id=i,**d)); return i
    # Each step: what it read, what it made. Times only where a step ran once, or for its last end.
    a = act('carryARM', 'Carry CHARM and SARM to the LINC template', 'python atlas21.py nmt',
            'CHARM and SARM of NMT v2.1 brought to the LINC template with the published transform of DANDI:001372.',
            [us, an], [NMT, T2, XF])
    arm = out('arm', 'CHARM and SARM on the LINC template', a)

    a = act('fitD99', 'Fit the D99 template to NMT v2.1', 'python atlas21.py d99',
            'Registration of the D99 v2.0 template to NMT v2.1 symmetric with ANTs SyN. Only the place of the atlas changes, not its names or numbers. The published transform of DANDI:001372 then brings it to the LINC template.',
            [us, an], [D99, NMT, T2, XF])
    d99 = out('d99', 'D99 v2 on the LINC template', a)

    a = act('fitHOMBA', 'Fit the Mac25Rhesus template to NMT v2.1', 'python homba3d.py',
            'Registration of Mac25Rhesus to NMT v2.1 symmetric with ANTs SyN, then the published transform of DANDI:001372. Brings the HOMBA basal ganglia to the LINC template.',
            [us, an], [MACT, MACA, NMT, T2, XF])
    hom = out('homba', 'HOMBA basal ganglia on the LINC template', a)

    a = act('pieces', 'Find the tissue and its pieces', 'python reduce.py 10; python masks.py; python bf2df.py; python pieces.py',
            'Small copies of the images, the tissue on them, and its pieces: halves of the brain, whole sections, hindbrain. Also a coarse fit of bright field to dark field at 56 um.',
            [us, an], ['bids:raw:.'])
    pieces = out('pieces', 'Pieces of tissue with a gray and white contrast', a)
    coarse = out('bf2df', 'Coarse transforms from bright field to dark field', a)

    a = act('place', 'Find the cutting plane and the first place of each section',
            'python fine.py C H; python place.py; python affine2d.py',
            'Search over depths and cutting angles in the LINC template, then a smooth curve over all sections. The depth range came from an order of the sections that compares Nissl with tracer images (levels.py). Tracer 29 and the right half of Nissl 46 were placed by their neighbors (add29.py, add46.py).',
            [us, pt], [pieces, T2] + FAs)
    first = out('place', 'Cutting angle, first depth and affine fit of each section', a)

    a = act('warp3d', 'Warp the brain to the template in 3-D',
            'python vol3d.py; python coherent.py; python vol3d.py affc volc; python warp3d.py linc volc lincD',
            'One volume of this brain built from its own sections, then a smooth 3-D warp to the LINC template. Every label goes through this warp. When it was computed, eight of the ten groups with a question about their order stood at the place that the images suggest. It was not computed again after they were moved.',
            [us, pt], [pieces, first, T2] + FAs)
    warp = out('warp3d', '3-D warp between this brain and the LINC template', a)

    a = act('ordertest', 'Compare the order by number with the images',
            'python order.py; python pairs2.py; python depth2.py; python order_groups.py ../out; python sections_in.py',
            'Likeness of neighboring sections, and depth in the template, for the order by number and for other orders. Ten groups are in question. How sure each case is was set by reading the results, by Claude, an AI model.',
            [us, pt], [pieces, T2] + FAs)
    groups = out('groups', 'Ten groups of sections whose order is in question', a)

    a = act('numberorder', 'Move ten groups of sections to number order', 'python order_state.py set number all',
            'Gives the sections of the ten groups the depths of their group, sorted by sample number. Nissl 45 to 47 are spread evenly between their neighbors. All other sections keep the depth of the step before.',
            [us], [first, groups])
    dep = out('depth', 'Final depth of each section in the LINC template', a)

    a = act('sectionfit', 'Fit each section to the template',
            'python refit.py lincC 1.5 .4; python res2d.py lincD 3 .8; python res2d.py lincC 1.5 .4',
            'A smooth bend in the plane of each section, after the 3-D warp, separately for each half of the brain and the hindbrain. The bend follows gray and white matter in the image. Sections that were moved got a new affine fit and a new bend. The right half of Nissl 46 has no bend, because a part of it is missing.',
            [us, pt], [pieces, dep, warp, T2] + FAs)
    fit = out('fit', 'Fit of each section', a)

    a = act('outlines', 'Draw outlines by eye for a test',
            'python marks.py; python marks2.py; python marks3.py; python marks4.py',
            'Outlines and points on some sections, drawn by eye by Claude, an AI model, not by an anatomist. The scripts hold the coordinates. No label is taken from them. They were used to choose between ways and settings of the fit, and the certainty values 1 and 2 rest on them.',
            [us], ['bids:raw:.'])
    outlines = out('outlines', 'Outlines drawn by an AI model, not by an anatomist', a)

    a = act('borders', 'Compare the borders of the atlases with the outlines', 'python maps.py eye',
            'Distance between the atlas border and the outline, for each structure and atlas. It is agreement between two estimates, not proof.',
            [us], [outlines, pieces, dep, warp, fit, arm, d99, hom])
    errors = out('errors', 'Distance between atlas borders and outlines', a)

    a = act('carry', 'Carry the regions onto the sections', 'python maps_vol.py; python maps.py make 4 all',
            'Every tissue pixel gets the region that the atlas has at its place in the template. After the fit, no border is moved to follow the image: places where gray and white matter of the image do not match the atlas are only marked (certainty 8). Tissue up to 1.25 mm outside the labels of the atlas gets the nearest label. Missing tissue is left out, not filled.',
            [us], [pieces, dep, warp, fit, arm, d99, hom])
    mp = out('maps', 'Region maps before they were written to the store', a)

    a = act('write', 'Write the label store', 'python store21.py STORE all; python dataset21.py OUT STORE TIMES.json COMMIT',
            'One OME-Zarr 0.6 with a group for each section, its tables and its sidecar. The place of the bright-field images comes from derivatives/bfdf, except for tracer 53, which has the coarse transform of bf2df.py.',
            [us], [mp, errors, groups, coarse, TERM, OBO, 'bids:bfdf:.'])
    D=[dict(Id='bids:raw:.',Label='Macaque MR243: Nissl and tracer sections'),dict(Id='bids:bfdf:.',Label='Bright field to dark field transforms'),dict(Id='bids:linc:.',Label='LINC macaque template, DANDI:001372')]
    return dict(act=dict(Activities=A),soft=dict(Software=S),env=dict(Environments=E),io={'Files':F,'Datasets':D,'prov:Entity':ent}),a,[T2]
# ---------------------------------------------------------------- files
AUTH=dict(Authors=['Marina Rita Celestine','Satrajit Ghosh','Kabilar Gunalan','Suzanne Haber','Julia Lehman','Chiara Maffei'],Funding=['National Institute of Mental Health, P50MH106435','National Institute of Mental Health, R24MH117295','National Institute of Neurological Disorders and Stroke, UM1NS132358'])
README=f'''# Region labels on the sections of MR243

**Made by software, not checked by an anatomist.** Nobody drew these regions on the sections. They come from public atlases that were fitted to the sections. Have an anatomist check them before you rely on them.

**The order of 27 images is in question.** All sections follow their sample numbers, Nissl before tracer at the same number. This is not a strict way from front to back: from section 40 on, hindbrain and cerebrum are separate pieces. Tracer 40 and 41 show only the hindbrain, and the hindbrain sections from 56 on begin further forward than the last sections of the cerebrum. `position_mm` in `sections.tsv` says where each section lies. In ten groups the images suggest another order. The labels of these sections carry a warning, and their names may be off by one level or more. The people who cut the brain will be asked.

All labels are in one file, OME-Zarr 0.6: `sub-MR243/micr/{NAME}.ome.zarr`.

```
sample-c19s50/labels/ARM               regions of CHARM and SARM; opens first
sample-c19s50/labels/D99               regions of D99 v2
sample-c19s32/labels/HOMBA             basal ganglia of HOMBA; only sections that have them
sample-c19s50/labels/certainty-ARM     how far to trust each place, one for each atlas
sample-c19s50/distance/ARM             distance to the nearest border, um
sample-c19s50/coordinateTransformations/template   the matching point in the LINC template, um
OME/segment_properties/ARM             names for Neuroglancer
```

`c19` are the tracer sections, `c09` the Nissl sections. An `a` or `b` at the end means that the section was scanned in parts. The root lists all sections and their images. One label pixel is about 14 um. The labels lie on the dark-field image of a tracer section and on the Nissl image. The `scene` of a tracer section holds the way to its bright-field images.

EXCEPTIONS

## Atlases

| Set | Atlas | Source | Please cite | Terms |
|---|---|---|---|---|
| `ARM` | CHARM and SARM, level 6, from the NMT v2.1 symmetric package | AFNI | Jung et al. 2021, doi:10.1016/j.neuroimage.2021.117997; Hartig et al. 2021, doi:10.1016/j.neuroimage.2021.117996 | AFNI states no license |
| `D99` | D99 v2.0 | AFNI | Saleem et al. 2021, doi:10.1016/j.neuroimage.2021.118759 | No license stated. AFNI asks to cite the paper and not to modify the labels |
| `HOMBA` | HOMBA, basal ganglia, 2025, on Mac25Rhesus | Allen Institute for Brain Science and BICAN | Ding et al. 2026, doi:10.64898/2026.07.30.741796 | CC BY 4.0 in the files |

- **Template of all sets:** LINC macaque template (Gonzales et al.), DANDI:001372, draft, CC BY 4.0.
- Names and numbers are those of the atlases. We only fitted the atlases to the sections. 9998 (white matter of the cerebrum) and 9999 (not assigned) are ours.
- Our part of the work is CC BY 4.0. The terms of the atlases above stay as they are.

## Certainty

| Value | Meaning |
|---|---|
| 1 | tested on this section |
| 2 | tested within 3 levels |
| 3 | not tested |
| 4 | near a border: closer than the border error |
| 5 | near a border between cortical areas: from the atlas only, not seen in the section |
| 6 | white matter |
| 7 | not assigned |
| 8 | gray and white matter of the image do not match the atlas here |
| 9 | the order of this section is in question |

"Tested" means that the border was compared with outlines drawn by eye by Claude, an AI model, not by an anatomist. It is agreement, not proof.

## Know before use

- **Most regions were not tested.** `regions_by_section.tsv` says it for each region on each section.
- Borders between cortical areas come from the atlas alone.
- **After the fit, no border was moved to follow the image.** Where gray and white matter of the image do not match the atlas, the place has certainty 8.
- Tissue up to 1.25 mm outside the labels of the atlas has the nearest label.
- The 3-D warp to the template was computed while eight of the ten groups stood at the place that the images suggest. After they were moved to number order, only their depth and their fit in the plane were computed again.
- The lower medulla lies below the template, and loose pieces have no place in it. In these sections all tissue is "not assigned": NOPLACE.
- **Weak places:** in Nissl 40, borders cross white matter at the side of the cortex, beside the hippocampus and at the outer edge of the thalamus. The ten groups with the order in question are the other weak place.
- Missing tissue is not filled.
- **Left and right are not confirmed.** They were inferred from marker holes in the tissue.

## Tables

- `seg-<set>_dseg.tsv`: number, name, abbreviation and color of each region. `mapping` is the general tissue class of BIDS (2 white matter, 8 cortex, 9 deep gray matter, 10 brainstem, 11 cerebellum), taken from the groups in the atlas. `uberon_id` is only in the HOMBA table, from the HOMBA ontology. We made no links between atlases of our own.
- `sections.tsv`: order, position, main regions and warning of each section.
- `regions_by_section.tsv`: area and certainty of each region on each section.

## Where they come from

`prov/` holds the steps, programs and source files, with checksums. It follows the draft of BIDS for provenance (BEP028, bids-specification pull request 2099, commit {DRAFT}). This is a draft, so the released BIDS validator does not know these files yet. The names of the images of each section are in the store, with their DANDI checksums.

Scripts: https://github.com/sensein/dandi-001762, folder atlas.

## A new run

A new run gives nearly the same labels, not exactly the same ones. Two runs were compared, on all 152 sections.

| Set | Tissue pixels that differ | Median Dice per region | Regions with Dice under 0.9 |
|---|---|---|---|
| `ARM` | 1.4 % | 0.985 | 30 of 672 |
| `D99` | 1.5 % | 0.983 | 16 of 361 |
| `HOMBA` | 0.06 % | 0.992 | 0 of 18 |

- The share of pixels leaves out Nissl 40 and tracer 42. There the first run had another cut of Nissl 40, and 12 % and 20 % of the pixels differ. This cut also changed the sections next to it a little. The other two columns hold all sections.
- A few small regions can appear or be gone: regions 1800 and 1821 of `ARM` and region 231 of `D99` were only in one of the two runs.
- These labels are from the second run. It used files made earlier for three parts: the small copies of the images (`reduce.py`), the downloaded atlases and templates, and the comparison with the depth of the template (`depth2.py`).
- The labels were made with the scripts of the commit above. This text was written with a later version of `dataset21.py`.
- This is agreement between two runs, not accuracy.
'''
SECJ={'order':'Order of the sections by their sample numbers. The Nissl section comes before the tracer section with the same number. Nissl 40 has two rows and one number. position_mm says where a section lies.','series':'tracer or Nissl.','sample_id':'Physical section, as in samples.tsv of the images.','section':'Section number.','part':'Part of the brain.','pieces':'Pieces that were fitted: R and L halves, W whole, H hindbrain.','order_by_images':'Order that the images suggest.','flag':'"order": the order is in question. "no place": the pieces have no place in the template.','verdict':'How clearly the images speak for the other order: strong, good or weak.','position_mm':dict(Description='Position along the cutting direction in the space of the LINC template, larger = more posterior. Not a distance measured in this brain.',Units='mm'),'position_sd_mm':dict(Description='Estimated uncertainty of the position (standard deviation).',Units='mm'),'main_regions':'The five largest regions of the set ARM on this section.','certainty':'Which structures were tested on this section or within 3 levels.','order_used':'Order that the labels follow.','position_mm_by_images':dict(Description='Position if the order of the images were used. Only for sections in question.',Units='mm'),'order_group':'Group of sections whose order is in question.','warning':'Text of the warning, if there is one.','no_place':'Why the section has no regions; n/a for sections with regions.'}
REGJ={'sample_id':'Group in the store: section, with a or b for halves.','image':'Image the labels were made on, relative to the raw dataset.','atlas':'Label set.','index':'Number of the region in this set.','name':'Name of the region in the atlas.','area_mm2':dict(Description='Area on this section.',Units='mm^2'),'certainty':'Whether the region was tested on this section, within 3 levels, or not.','tested_as':'Structure whose outlines were used for the test.','border_error_mm':dict(Description='Worst mean distance between the atlas border and the outlines near this section.',Units='mm'),'border_from_atlas_only':'Share of the border that comes from the atlas alone (0 to 1).'}
SEGJ={'index':'Number of the region, as in the atlas. 9998 and 9999 are ours.','name':'Name in the atlas.','abbreviation':'Abbreviation in the atlas.','color':'Color for display.','mapping':'General tissue class of BIDS, from the groups in the atlas. n/a where the atlas does not say it.','plain_name':'Name without the prefix for the side.','side':'Side of the brain.','part':'CHARM (cortex) or SARM (below the cortex).','group':'Group in the atlas.','subgroup':'Subgroup in the atlas.','homba_id':'Identifier in HOMBA.','uberon_id':'Identifier in UBERON that the HOMBA ontology gives for this region.'}
J=lambda d:{k:(v if isinstance(v,dict) else dict(Description=v)) for k,v in d.items()}
def w(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(x if isinstance(x,str) else json.dumps(x,indent=1,ensure_ascii=False)+'\n')
def join(items):
    """'a', 'a and b', 'a, b and c'"""
    if len(items) < 2:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def plain_name(path):
    """sample-c19s74a -> tracer 74a"""
    series, section = re.fullmatch(r'sample-(c\d+)s(\d+[ab]?)', path).groups()
    return ('tracer ' if series == 'c19' else 'Nissl ') + section.lstrip('0')


def find_exceptions(store, root):
    """Reads every sample of the store and sorts out those that differ from the rule in the README."""
    found = {key: [] for key in ('on bright field', 'no bright field', 'two bright field', 'coarse', 'no place', 'pixel size', 'partly not assigned')}
    for sample in root['samples']:
        name = plain_name(sample['path'])
        attributes = json.loads((store / sample['path'] / 'zarr.json').read_text())['attributes']
        ours = attributes['allineate']
        is_tracer = name.startswith('tracer')
        on_dark_field = ours['image'].endswith('DF')
        bright_field = [t for t in attributes['ome']['scene']['coordinateTransformations'] if t['type'] == 'affine']
        if is_tracer and not on_dark_field:
            found['on bright field'].append(name)
        if is_tracer and on_dark_field and not bright_field:
            found['no bright field'].append(name)
        if len(bright_field) > 1:
            found['two bright field'].append(name)
        if 'bright_field_note' in ours:
            found['coarse'].append(name)
        if 'no_place' in ours:
            found['no place'].append(name)
        if 'pixel_size' in ours:
            found['pixel size'].append(name)
        if 'not_assigned_note' in ours:
            found['partly not assigned'].append(name)
    return found


def no_place_column(store, root, table):
    """For each row: why the section has no regions, as the store says it."""
    reasons = {}
    for sample in root['samples']:
        ours = json.loads((store / sample['path'] / 'zarr.json').read_text())['attributes']['allineate']
        if 'no_place' in ours:
            reasons[sample['series'], sample['section']] = ours['no_place']
    return [reasons.get((row.series, int(row.section)), '') for row in table.itertuples()]


def readme_text(store, root, commit):
    """README with the lines that are read from the store."""
    found = find_exceptions(store, root)
    lines = ['Exceptions:', '']
    lines.append(f"- {join(found['on bright field'])}: the labels lie on the bright-field image. There is no dark-field image.")
    lines.append(f"- {join(found['no bright field'])}: no way to a bright-field image.")
    lines.append(f"- {join(found['two bright field'])}: two bright-field images each.")
    lines.append(f"- {join(found['coarse'])}: the way to the bright-field image is a coarser fit of ours, not the one in `derivatives/bfdf`.")
    lines.append(f"- {join(found['pixel size'])}: the image file has no pixel size. The size of the other sections is assumed.")
    lines.append(f"- {join(found['partly not assigned'])}: `not_assigned_note` says which parts have no name, and why.")
    lines = [line[:2] + line[2].upper() + line[3:] if line.startswith('- ') else line for line in lines]
    text = README.replace('EXCEPTIONS', '\n'.join(lines))
    text = text.replace('NOPLACE', join(found['no place']))
    return text.replace('folder atlas.\n', f'folder atlas, commit {commit}.\n')


def write(out,store,times,commit):
    assert re.fullmatch('[0-9a-f]{40}',commit),'full commit needed'
    one_,two=Path(out)/'step1',Path(out)/'step2'; L=one_/'derivatives/labels'; S=Path(store); Z=next(S.glob('sub-MR243/micr/*.ome.zarr')); root=json.loads((Z/'zarr.json').read_text())['attributes']['allineate']; key='samples' if 'samples' in root else 'sections'
    P,last,near=prov(json.loads(Path(times).read_text()),commit); made=[]
    for g in root[key]: img=json.loads((Z/g['path']/'zarr.json').read_text())['attributes']['allineate'].get('image'); made.append(uri(NEW[img]) if img in NEW else img)
    w(L/'README.md',readme_text(Z, root, commit)); w(L/'.bidsignore','sub-*/micr/*_dseg.*\nprov\nsections.*\nregions_by_section.*\n')
    w(L/'dataset_description.json',dict(Name='Region labels on the sections of MR243',BIDSVersion='1.11.2',DatasetType='derivative',License='CC-BY-4.0',GeneratedBy=[dict(Name='dandi-001762, folder atlas',Version='commit '+commit,Description='Regions of three public atlases fitted to the sections by software, not checked by a person. The steps are in prov/.',CodeURL='https://github.com/sensein/dandi-001762')],SourceDatasets=[dict(URL='../../rawbids/'),dict(URL='../bfdf/'),dict(URL=LINKS['linc'],Version='draft of December 2026')],DatasetLinks=LINKS,**AUTH))
    w(L/f'sub-MR243/micr/{NAME}.json',dict(Description='Regions of CHARM and SARM, D99 v2 and HOMBA on each section, with certainty. Made by software, not checked by a person.',Manual=False,SpatialReference='orig',Sources=sorted(made)+near,GeneratedBy=[last],SidecarGeneratedBy=[last]))
    for k,v in P.items(): w(L/f'prov/prov-labels_{k}.json',v)
    w(L/'prov/provenance.tsv','provenance_id\tdescription\nprov-labels\tFrom three public atlases to region labels on the sections, by software.\n'); w(L/'descriptions.tsv','desc_id\tdescription\ndesc-labels\tRegions of several atlases and their certainty in one file\n')
    for s,t in tables().items(): t.to_csv(L/f'seg-{s}_dseg.tsv',sep='\t',index=False); w(L/f'seg-{s}_dseg.json',{'Description':f'Regions of the set {s}. index: number as in the atlas; 9998 and 9999 are ours. mapping: general tissue class of BIDS, from the groups in the atlas; n/a where the atlas does not say it.','SpatialReference':'orig',**J({c:SEGJ.get(c) or (f'Level {c[5]} of the atlas: '+('name' if 'name' in c else 'number')+' of the region that holds this one.') for c in t if c not in('index','mapping')})})
    t=pd.read_csv(S/'sections.tsv',sep='\t',dtype=str,keep_default_na=False).drop(columns='picture',errors='ignore'); gr=lambda x:OS.GROUP.get(('F' if x.series!='Nissl' else 'N',int(x.section)),'n/a'); t['order_group']=[gr(x) for x in t.itertuples()]; t['no_place']=no_place_column(Z,root,t); t=t[['sample_id']+[c for c in t if c!='sample_id']].replace('','n/a'); t.to_csv(L/'sections.tsv',sep='\t',index=False); w(L/'sections.json',J({c:SECJ[c] for c in t}))
    r=pd.read_csv(S/'regions_by_section.tsv',sep='\t',dtype=str,keep_default_na=False).rename(columns={'section':'sample_id'}); r['image']=[NEW[i][len(RAW):] if i in NEW else i for i in r.image]; r.to_csv(L/'regions_by_section.tsv',sep='\t',index=False); w(L/'regions_by_section.json',J({c:REGJ[c] for c in r}))
    # order table of the dataset
    K=two/'derivatives/stack'; N=Path(T_+'now/derivatives/stack'); q=pd.read_csv(N/'stack.tsv',sep='\t',dtype=str,keep_default_na=False); one=t.drop_duplicates('sample_id'); one=one.set_index('sample_id')
    for i,x in q.iterrows():
        v=one.loc[x.sample_id] if x.sample_id in one.index else None
        for a,b in(('order','order'),('position_mm','position_mm'),('position_sd_mm','position_sd_mm'),('order_by_images','order_by_images'),('position_mm_by_images','position_mm_by_images'),('order_group','order_group')): q.loc[i,a]=v[b] if v is not None else 'n/a'
        q.loc[i,'position_source']='automatic fit to a template, not checked by a person' if q.position_mm[i]!='n/a' else 'not known'
    q['o']=pd.to_numeric(q.order,errors='coerce'); q=q.sort_values(['o','filename'],na_position='last').drop(columns='o'); K.mkdir(parents=True,exist_ok=True); q.to_csv(K/'stack.tsv',sep='\t',index=False)
    j=json.loads((N/'stack.json').read_text()); j['order']=dict(Description='Order by the sample numbers. The Nissl section comes before the tracer section with the same number. Both images of one section have the same number.'); j['order_by_images']=dict(Description='Order that the images suggest. It differs from "order" only in the groups named in order_group.'); j['position_mm_by_images']=dict(Description='Position if the order of the images were used. n/a where both orders give the same.',Units='mm'); j['order_group']=dict(Description='Group of sections whose order is in question; n/a for all others.'); w(K/'stack.json',j)
    n=(q.order_group!='n/a').sum(); w(K/'README.md',f'''# Order and position of the sections

`stack.tsv` has one line for each image: section, stain, order and position along the cutting direction. `stack.json` explains the columns.

- **`order` follows the sample numbers,** Nissl before tracer at the same number. Before version 0.3.1 it followed the images.
- **In ten groups the images suggest another order** ({n} images). `order_by_images` holds that order and `order_group` names the group. The people who cut the brain will be asked.
- The positions come from an automatic fit of the sections to a macaque template. **No person checked them.**
- They are places in the template, not distances measured in this brain.
- Sections without a position have n/a there. They stand at their number, like all others.
''')
    w(K/'.bidsignore',(N/'.bidsignore').read_text()); d=json.loads((N/'dataset_description.json').read_text()); d['GeneratedBy'][0]['Version']='commit '+commit; d['GeneratedBy'][0]['Description']='Order by the sample numbers; positions from an automatic fit of the sections to a macaque template.'; w(K/'dataset_description.json',d)
    x=Path(T_+'now/README.md').read_text(); a=x.index('- `derivatives/atlas/`'); b=x.index('The scripts are at'); new='- `derivatives/labels/`: regions of three public atlases on the sections, all in one file. **Made by software, not checked by an anatomist.** All sections follow their sample numbers; in ten groups the images suggest another order. Its README names the atlases and their terms.\n'; end=x[b:].replace('version 0.2.1','commit '+commit); s='- `derivatives/stack/`: a table with the best known order and position of the sections.\n'; assert s in x
    w(one_/'README.md',x[:a].replace(s,'- `derivatives/stack/`: a table with the order and position of the sections that the older maps in `derivatives/atlas/` use. The new labels have their own table, `derivatives/labels/sections.tsv`.\n')+new+'- `derivatives/atlas/`: the older maps of a few regions, placed by automatic registration. No person checked them. They will be removed later; use `derivatives/labels/`.\n\n'+end); w(two/'README.md',x[:a].replace(s,'- `derivatives/stack/`: a table with the order and position of the sections.\n')+new+'\n'+end)
    c='0.3.0 DATE\n  - New region labels in derivatives/labels: CHARM and SARM, D99 v2 and HOMBA, one file for all sections. Made by software, not checked by an anatomist.\n  - They follow the sample numbers. The older maps in derivatives/atlas and the table in derivatives/stack follow the order that the images suggest.\n'+Path(T_+'now/CHANGES').read_text(); w(one_/'CHANGES',c); w(two/'CHANGES','0.3.1 DATE\n  - The older maps in derivatives/atlas are gone. Use derivatives/labels.\n  - The order in derivatives/stack now follows the sample numbers. The order that the images suggest has its own column.\n'+c)
if __name__=='__main__': write(*sys.argv[1:5])
