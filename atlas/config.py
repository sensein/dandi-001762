"""Settings of the published maps. Thresholds were fixed after the first two mark sets and before the third and fourth were opened."""
import json,os,pickle,pandas as pd
from levels import region as REGION
from names import homba
STACK=os.environ.get('STACK_DIR',os.path.abspath('../..')); DEEP,CTX='lincD','lincC'
SIG_DEEP=.35; SIG_CTX=1.; SIG_CTX_TOP=2.5; DW=.4; TILT=1.5; DRAWS=24; STEADY=.8; MIN_OUTLINE=.90; MIN_GRAY=.75; MIN_AREA=.3
# a name is published only if its test passed: median border distance <= 0.5 mm, no outline missed or > 1 mm off among the levels where it is given
_T='../out/tests.json'; TESTS=json.load(open(_T)) if os.path.exists(_T) else {}
_A='../out/apply.json'; APPLY={int(k):v for k,v in json.load(open(_A)).items()} if os.path.exists(_A) else {}
DEEPV=[1045,1048,1056,1057,1091,1199,1105,1151,1012,1016]
DAMAGED={'mr243Nissl_c09_s18n','mr243Nissl_c09_s34n','mr243Nissl_c09_s43n','mr243Nissl_c09_s48n','mr243Nissl_c09_s61n','mr243FS_c19_s23nDF','mr243FS_c19_s45nDF','mr243FS_c19_s46nDF','mr243FS_c19_s54nDF','mr243FS_c19_s55nDF'}
IM=pd.read_csv(STACK+'/info/images.tsv',sep='\t').set_index('path'); PL=pd.read_csv('../out/v2/pieces.tsv',sep='\t')
QC=pd.read_csv(f'../out/v2/qc_{CTX}.tsv',sep='\t') if os.path.exists(f'../out/v2/qc_{CTX}.tsv') else None; _B=STACK+'/bfdf/out/final.pkl'; BFDF=pickle.load(open(_B,'rb')) if os.path.exists(_B) else []
# pallidum: the HOMBA border missed the limit (0.51 mm), so its names go on the SARM border
# HOMBA: map value -> structure of the test, value given in the published map (parent where the finer border has no test)
HOMBAV=[121,122,125,126,127,2446]; HGROUP={121:1045,122:1045,123:1045,125:1048,126:1048,127:1048,2446:1048,132:1056,133:1057,198:1091,360:1199}
HOUT={121:120,122:120,123:120,125:124,126:124,127:124,2446:124,132:132,133:133,198:198,360:360}
TO_HOMBA={1056:('HOMBA:10343',''),1057:('HOMBA:10344',''),3001:('HOMBA:10159',''),246:('HOMBA:10269',''),1105:('HOMBA:10390',''),1151:('HOMBA:10429',''),1012:('HOMBA:AA30093',''),1016:('HOMBA:10361',''),4001:('HOMBA:10656','')}
_H,_U=homba(); HV={k:int(v) for k,v in _H.annotation_value.items()}
