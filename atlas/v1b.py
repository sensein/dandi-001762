"""V1 borders (Nissl layers, first and second set) against the atlas V1 border along the cortex; any mapping."""
import json,numpy as np,sys
from scipy import ndimage as ndi
import labels as L1, labels2 as L2
def run(f,lab=lambda p:L1.vote('CHARM_6',p),quiet=False):
    D={}
    for fn in('../out/marks/v1.json','../out/marks2/marks2.json'):
        j=json.load(open(fn)); j=j['points'] if 'points' in j else {k:v['points'] for k,v in j['sections'].items() if v['points']}
        for im,ps in j.items():
            for n,(x,y) in ps.items():
                P=.06; X,Y=np.meshgrid(np.arange(x-8,x+8,P),np.arange(y-8,y+8,P)); a=lab(f(f'{im}_{n[0]}',X,Y)); v=a==246; o=(a>0)&~v&(a<1000); b=v&ndi.binary_dilation(o,iterations=6); d=np.hypot(X-x,Y-y)[b]; D[im[-5:].strip('_')+' '+n]=float(d.min()) if len(d) else 8.
    return D
if __name__=='__main__':
    T={'v1':run(L1.points)}; [T.__setitem__(t,run(lambda k,X,Y,t=t:L2.points(k,X,Y,t),(lambda p:L2.vote('mac_CHARM_6',p)) if t.startswith('mac') else (lambda p:L1.vote('CHARM_6',p)))) for t in sys.argv[1:]]
    ks=list(T['v1']); print('mm'.ljust(28),*[t.rjust(10) for t in T]); [print(k.ljust(28),*[f'{T[t][k]:10.2f}' for t in T]) for k in ks]
    for nm,q in(('first set',ks[:10]),('second set',ks[10:])): print(nm.ljust(28),*[f'{np.median([T[t][k] for k in q]):10.2f}' for t in T],'median')
