"""Third set, for the final check only: structures without a test so far. Set by Claude by eye before the final settings were chosen. central_sulcus = deepest point of the sulcus whose upper bank has no granular layer (area 4) and whose lower bank has a dense one (area 3b), seen in Nissl 37 and 38; tracer 38 by its shape."""
import json,time
S={}
def add(img,x0,y0,s,polys,pts={}): S[img]=dict(polygons={k:[[round(x0+a/s,3),round(y0+b/s,3)] for a,b in v] for k,v in polys.items()},points={k:[round(x0+v[0]/s,3),round(y0+v[1]/s,3)] for k,v in pts.items()})
add('mr243FS_c19_s29n',6,12,26,dict(
amygdala_L=[(170,475),(240,468),(310,490),(355,545),(362,625),(345,660),(290,662),(210,655),(160,630),(150,560)],amygdala_R=[(790,480),(740,465),(650,475),(595,545),(590,620),(605,660),(660,662),(755,655),(790,630),(797,560)],
GPi_L=[(290,340),(355,350),(390,410),(380,435),(330,440),(255,440),(245,400),(265,350)],GPi_R=[(690,335),(715,370),(710,410),(700,435),(610,430),(575,410),(600,380),(650,340)]))
add('mr243Nissl_c09_s30n',0,0,21,dict(
amygdala_L=[(300,660),(390,670),(410,705),(465,745),(475,800),(430,845),(360,855),(300,840),(292,760),(295,700)],amygdala_R=[(850,660),(760,660),(730,710),(660,745),(645,800),(690,848),(760,858),(830,845),(838,760),(848,700)]))
add('mr243FS_c19_s28nDF',4,10,28,dict(GPi_L=[(365,400),(400,385),(440,400),(465,430),(440,485),(370,500),(355,450)],GPi_R=[(665,420),(700,390),(740,385),(775,420),(780,470),(740,490),(670,480),(655,450)]))
add('mr243FS_c19_s33nDF',0,0,23,dict(hippocampus_L=[(262,765),(300,735),(380,690),(425,690),(430,725),(390,745),(370,790),(330,815),(285,825),(265,800)],hippocampus_R=[(690,700),(740,695),(800,720),(850,765),(855,800),(830,825),(780,830),(735,790),(700,760)]))
add('mr243Nissl_c09_s37n',27,0,55,{},dict(R_central_sulcus=(710,810)))
add('mr243Nissl_c09_s38n',3,0,60,{},dict(L_central_sulcus=(900,870)))
add('mr243FS_c19_s38nDF',0,0,22,{},dict(L_central_sulcus=(420,315),R_central_sulcus=(795,320)))
json.dump(dict(set_at=time.strftime('%F %T'),by='Claude, by eye; not checked by an anatomist',sections=S),open('../out/marks2/marks3.json','w'),indent=1)
