"""V1 borders in two sections further forward (Nissl 50 and 53), for the final check only; same way as before."""
import json,time
p={'mr243Nissl_c09_s53n':dict(L_calc_dorsal=[18.2,19.4],L_calc_ventral=[15.5,17.9],R_calc_dorsal=[30.8,19.4],R_calc_ventral=[34.7,17.9]),'mr243Nissl_c09_s50n':dict(L_calc_dorsal=[20.3,22.4],R_calc_dorsal=[36.6,22.1])}
json.dump(dict(set_at=time.strftime('%F %T'),points=p),open('../out/marks2/marks4.json','w'),indent=1)
