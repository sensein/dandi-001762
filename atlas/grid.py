"""section picture (mirrored to subject orientation, right = subject right) with a mm grid; grid.py image out x0 x1 y0 y1 scale(px/mm)"""
import cv2,numpy as np,sys
b,o,x0,x1,y0,y1,s=sys.argv[1],sys.argv[2],*map(float,sys.argv[3:8]); P=.02808
i=cv2.imread(f'../reduced/r64/{b}.png')[:,::-1]
if 'DF' in b: i=np.clip(255*(i/np.percentile(i,99.7))**.6,0,255).astype(np.uint8)
else:
    f=i.min(2)>250; v=i[~f]; lo,hi=np.percentile(v,[1,97],axis=0); lo=lo.min(); i=np.clip((i-lo)/(hi.max()-lo)*255,0,255).astype(np.uint8)
g=np.stack(np.meshgrid(np.arange(x0,x1,1/s),np.arange(y0,y1,1/s))).astype(np.float32); a=cv2.remap(cv2.GaussianBlur(i,(0,0),.5/s/P+.3),g[0]/P-.5,g[1]/P-.5,1,borderValue=(255,)*3)
for x in range(int(np.ceil(x0)),int(x1)+1):
    c=(0,0,255) if x%5==0 else None; X=int((x-x0)*s)
    if c: cv2.line(a,(X,0),(X,a.shape[0]),c,1); cv2.putText(a,str(x),(X+2,12),0,.42,(0,120,0) if 'DF' not in b else (0,255,0),1)
for y in range(int(np.ceil(y0)),int(y1)+1):
    Y=int((y-y0)*s)
    if y%5==0: cv2.line(a,(0,Y),(a.shape[1],Y),(0,0,255),1); cv2.putText(a,str(y),(2,Y-2),0,.42,(0,120,0) if 'DF' not in b else (0,255,0),1)
cv2.imwrite(o,a)
