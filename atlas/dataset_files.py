"""README, dataset_description and .bidsignore of the derivative dataset, plus the source of every sentence for bids/statements.tsv."""
import os,sys,json,csv,pandas as pd
os.environ.setdefault('STACK_DIR',os.path.abspath('../..')); sys.path.insert(0,os.environ.get('BIDS_TOOLS','../../bids'))
OUT=os.environ.get('ATLAS_OUT','../out/bids'); T=json.load(open('../out/tests.json')); A=json.load(open('../out/apply.json')); st=pd.read_csv(OUT+'/stack.tsv',sep='\t'); n=st.slide.nunique(); left=pd.read_csv('../out/left_out_v2.tsv').shape[0]
pt=pd.read_csv('../out/pubtest.tsv',sep='\t'); g=pt[pt.published_mm2>0].groupby(['seg','structure']).right.agg(['median','min','size'])
nm={'caudate':'caudate nucleus (head and body)','putamen':'putamen','pallidum':'globus pallidus, both divisions','GPi':'internal division of the globus pallidus','STN':'subthalamic nucleus','thalamus':'thalamus','LGN':'lateral geniculate nucleus'}
S=T['SARM/CHARM']; H=T['HOMBA']; row=lambda k:f"| {nm[k]} | {S[k]['outlines']} | {S[k]['border_median_mm']:.2f} mm | {('%.2f mm'%H[k]['border_median_mm']) if k in ('caudate','putamen') else 'uses the CHARM and SARM border'} | {round(100*g.loc[('CHARMSARM',k),'median'])} % |"
gpi=pt[(pt.seg=='CHARMSARM')&(pt.structure=='GPi')&(pt.published_mm2>0)].covered.median(); assert .2<gpi<.3; quarter='a quarter'
c_=pt[pt.seg=='CHARMSARM']; used,all_=int(c_.set.isin(['/marks','marks2']).sum()),len(c_)
def low(seg): q=pt[(pt.seg==seg)&(pt.published_mm2>0)]; r=q.loc[q.right.idxmin()]; return f"{round(100*r.right)} % ({nm[r.structure].split(' (')[0]})"
R=[]
def s(t,kind,src): R.append((t,kind,src)); return t
v=T['V1']['calcarine']
txt=f'''# Region maps for the sections of MR243

{s('**No person drew or checked these regions.**','how the dataset is built','atlas/README.md: maps come from publish.py')} {s('They come from public atlases and were placed on the sections by automatic registration.','how the dataset is built','atlas/warp3d.py, atlas/res2d.py, atlas/publish.py')} {s('Have an anatomist check them before you rely on them.','advice','follows from the first sentence')}

{s(f'{n} of the {n+left} images have maps.','count','stack.tsv, left_out_v2.tsv')} {s('The others show the lower medulla, which lies below the template, loose pieces of tissue, or a torn hemisphere.','how the dataset is built','atlas/levels.py, atlas/config.py')}

## Files

- {s('`*_seg-CHARMSARM_dseg.ome.zarr`: borders from the atlases CHARM and SARM.','how the dataset is built','atlas/publish.py')}
- {s('`*_seg-HOMBA_dseg.ome.zarr`: names, numbers and colors from HOMBA, the ontology of BICAN.','how the dataset is built','atlas/publish_write.py')} {s('Caudate and putamen have the borders of the HOMBA map; the other regions have the borders of CHARM and SARM.','how the dataset is built','atlas/publish.py, column border_source of seg-HOMBA_dseg.tsv')}
- {s('In each of them, `labels/regions` holds the regions and `labels/side` the left (1) and right (2) half of the brain.','how the dataset is built','atlas/publish_write.py')}
- {s('`*_from-image_to-LINCtemplate_mode-points_xfm.nii.gz`: for points of the image, the matching point in the LINC macaque template, in mm.','how the dataset is built','atlas/publish_write.py')} {s('It is a map of points, not an affine transform, and it is empty where no region is assigned, so the metadata of the images do not have it.','how the dataset is built','atlas/publish.py; bids/to_v06.py')}
- {s('`*_desc-area_stats.tsv`: area of each region.','how the dataset is built','atlas/publish_write.py')}
- {s('`seg-CHARMSARM_dseg.tsv` and `seg-HOMBA_dseg.tsv`: number, name, color, HOMBA and UBERON id, and test result of each region.','how the dataset is built','atlas/publish_write.py')}
- {s('`stack.tsv`: position of each section and quality of its fit, one line for each piece of a section.','how the dataset is built','atlas/publish_write.py')} {s('`stack.json` explains the columns.','how the dataset is built','atlas/dataset_files.py')}

{s('One label pixel covers 32 x 32 image pixels, about 14 µm.','calculated','32 x 0.438748 µm')} {s('The labels lie on the image as it is stored.','how the dataset is built','atlas/publish.py')} {s('Where a bright-field image holds a transform to its dark-field image, its region maps hold the same one, so both open in the same place.','how the dataset is built','bids/to_v06.py')}

## What the values mean

- {s('0: no tissue.','how the dataset is built','atlas/publish.py')}
- {s('**9999: not assigned.**','how the dataset is built','atlas/publish.py')} {s('The place is not sure enough, or the region was not tested.','how the dataset is built','atlas/RULE.md')} {s('It does not mean that the atlas has no name for it.','how the dataset is built','atlas/RULE.md')}
- {s('All other values: see the two tables.','how the dataset is built','seg-CHARMSARM_dseg.tsv, seg-HOMBA_dseg.tsv')}

{s('A narrow strip along most borders is not assigned, because the borders are not known better than the tests below show.','how the dataset is built','atlas/RULE.md, rule 3')} {s(f'The areas in the tables are therefore smaller than the true areas, often much smaller: for the internal division of the globus pallidus, about {quarter} of the outlined area.','test result','pubtest.tsv, column covered: median %.2f'%gpi)} {s('**Do not use them as sizes of the regions.**','advice','follows from the sentence before')}

## How right are they?

{s('Outlines were drawn by eye by Claude, an AI model, not by an anatomist, before the final alignment was chosen.','record of the work','atlas/marks.py to marks4.py')} {s('Most of them were also used to choose it, so the error on other sections may be larger.','record of the work',f'the first two of four sets, {used} of {all_} outlines (pubtest.tsv); atlas/tests.py')} {s('The table shows how far the atlas borders lie from these outlines (median), and how much of the published area lies inside them.','test result','tests.json, pubtest.tsv')}

{s('| Region | Outlines | Border, CHARM and SARM | Border, HOMBA map | Published area inside the outline (median, CHARM and SARM map) |','table head','atlas/dataset_files.py')}
|---|---|---|---|---|
'''
for k in('caudate','putamen','pallidum','GPi','thalamus','LGN'):
    if ('CHARMSARM',k) in g.index: txt+=s(row(k),'test result','tests.json, pubtest.tsv')+'\n'
txt+=f'''
{s('The last column uses only outlines where the region was published.','how the dataset is built','atlas/pubtest.py')} {s(f"The lowest single value is {low('CHARMSARM')}; in the HOMBA map it is {low('HOMBA')}.",'test result','pubtest.tsv')}

{s('Cerebral cortex, cerebral white matter, cerebellum and brainstem are also given.','how the dataset is built','seg-CHARMSARM_dseg.tsv')} {s('Their borders were not tested.','record of the work','tests.json has no test for them')}

{s(f"The border of the primary visual cortex around the calcarine sulcus was compared with the cell layers in Nissl at {v['n']} points: median {v['median_mm']} mm, 90 % within {v['p90_mm']} mm.",'test result','tests.json')} {s('On the outer surface of the occipital lobe it is 0.6 to 2.7 mm off, so the name is not given there.','test result','atlas/tests.py, points operculum')}

{s('Lobes and other cortical areas are not given: there was no test that they passed.','test result','atlas/RULE.md')} {s('Amygdala, hippocampus, substantia nigra and subthalamic nucleus were tested, did not pass, and are not given.','test result','tests.json, atlas/apply.py')}

{s('**Left and right are not confirmed.**','inference','no label on the slides')} {s('We inferred them from marker holes in the tissue, which a published description places in the left hemisphere.','inference','github.com/lincbrain/fiber_template, docs/tutorials/03_histology.md; seen in the sections')} {s('If this is right, the left side of the brain is on the right in the images as stored.','inference','same as the sentence before')} {s('`labels/side` and the column `side` use this.','how the dataset is built','atlas/publish.py')}

{s('The LINC template also has a blockface channel, which was built from photographs of 21 brains, one of them this animal.','published description','README of DANDI:001372, section How the template was made: MM1 to MM15, MF5 to MF10; MR243 is MM1')} {s('We did not use that channel.','how the dataset is built','atlas/pose.py and the later steps read only the MRI channels')} {s('The MRI channels come from four other brains.','published description','README of DANDI:001372: MF1 to MF4')}

## Sources and licenses

- {s('Template: LINC macaque template (Gonzales et al., "A multimodal macaque template for aligning ex vivo MRI and microscopy"), DANDI:001372 (draft), CC BY 4.0.','license text','dataset_description.json and README of DANDI:001372')}
- {s('CHARM, SARM and tissue classes: NMT v2.0 symmetric (Jung et al. 2021, doi:10.1016/j.neuroimage.2021.117997; Hartig et al. 2021, doi:10.1016/j.neuroimage.2021.117996).','citation','README of tpl-NMT31Sym, TemplateFlow')} {s('TemplateFlow distributes them under CC0 1.0; AFNI states no license.','license text','README of tpl-NMT31Sym, TemplateFlow')}
- {s('HOMBA map on the Mac25Rhesus template and HOMBA terms, version 2025: Allen Institute for Brain Science and BICAN (Ding et al. 2026, doi:10.64898/2026.07.30.741796).','citation','data_description.json in the bucket allen-atlas-assets')} {s('The files of the Allen Institute state CC BY 4.0; the BALSA page for the same maps lists the WU-Minn HCP terms.','license text','data_description.json in the bucket allen-atlas-assets; https://balsa.wustl.edu/reference/ggDBg')}

{s('Rules, scripts and versions: https://github.com/sensein/dandi-001762, folder atlas.','how the dataset is built','repository')}
'''
open(OUT+'/README.md','w').write(txt); open(OUT+'/.bidsignore','w').write('*_dseg.ome.zarr\n*_dseg.json\n*_dseg.tsv\n*_stats.tsv\n*_xfm.nii.gz\n*_xfm.json\nstack.tsv\nstack.json\n')
json.dump(dict(Name='Region maps for the sections of MR243',BIDSVersion='1.11.2',DatasetType='derivative',License='CC-BY-4.0',GeneratedBy=[dict(Name='atlas',Version='0.2.0',Description='Atlas regions carried onto the sections by automatic registration, not checked by a person.',CodeURL='https://github.com/sensein/dandi-001762')],SourceDatasets=[dict(URL='../../rawbids/'),dict(URL='https://dandiarchive.org/dandiset/001372/draft'),dict(URL='https://github.com/templateflow/tpl-NMT31Sym'),dict(URL='https://allen-atlas-assets.s3.us-west-2.amazonaws.com')]),open(OUT+'/dataset_description.json','w'),indent=1)
D=lambda t,**k:dict(Description=t,**k)
J=dict(slide=D('Old name of the image file.'),filename=D('Image, relative to the folder rawbids.'),
 piece=D('Part of the section that was placed.',Levels=dict(whole='whole section',left='left hemisphere (left and right are inferred, see README.md)',right='right hemisphere',hindbrain='cerebellum and brainstem')),
 cutting_level=D('Number of the level along the brain, from front to back.'),depth_mm=D('Position along the cutting direction in the template, larger = more posterior.',Units='mm'),depth_sd_mm=D('Estimated uncertainty of the position (standard deviation).',Units='mm'),
 tilt_deg=D('Tilt of the cutting plane in the template.',Units='degree'),tilt_sd_deg=D('Estimated uncertainty of the tilt.',Units='degree'),outline_dice=D('Overlap of the outlines of tissue and template (Dice), 1 = full overlap.'),
 gray_white_agreement=D('Share of the area where the image and the template agree on gray or white matter.'),damaged=D('True if the section was marked as damaged, by eye. Such a piece gets only the names cerebral cortex and cerebral white matter.'),
 names_beyond_tissue=D('True if the piece may have names other than cerebral cortex and cerebral white matter: outline_dice at least 0.90, gray_white_agreement at least 0.75, and not damaged.'),
 assigned_percent_CHARMSARM=D('Share of the tissue in the image that has a name in the CHARM and SARM map.',Units='percent'),assigned_percent_HOMBA=D('The same for the HOMBA map.',Units='percent'))
assert set(J)==set(st.columns),set(J)^set(st.columns); json.dump(J,open(OUT+'/stack.json','w'),indent=1)
w=csv.writer(open('../out/statements_atlas.tsv','w'),delimiter='\t',lineterminator='\n'); w.writerow(['file','statement','kind','source']); [w.writerow(['derivatives/atlas/README.md',t,k,z]) for t,k,z in R]; print(len(R),'statements')
