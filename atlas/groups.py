"""The ten flagged groups as lists: order by number, order by images. Steps that differ between both orders are the test; the same pattern is shifted over sections 3-39 as a control."""
G=[('F50/51','F',[49,50,51,52],[49,51,50,52]),('F54/55','F',[52,53,54,55],[52,53,55,54]),('F59/60','F',[58,59,60,61],[58,60,59,61]),('F66','F',[63,64,65,66,67],[63,66,64,65,67]),
   ('N41/42','N',[40,41,42,43],[40,42,41,43]),('N43/44','N',[42,43,44,48],[42,44,43,48]),('N45-47','N',[*range(44,58)],[44,48,49,50,51,52,53,54,55,56,45,47,46,57]),('N51-55','N',[50,51,52,53,54,55,56],[50,52,51,55,53,54,56]),
   ('N69','N',[66,67,68,69,70],[66,69,67,68,70]),('N73/74','N',[72,73,74],[72,74,73])]
HIND={'F59/60','F66','N69','N73/74'}
def edges(a,b):
    e=lambda q:{tuple(sorted(x)) for x in zip(q,q[1:])}; x,y=e(a),e(b); return sorted(x-y),sorted(y-x)   # steps only in the number order, only in the image order
def discordant(a,b): return [(x,y) for i,x in enumerate(b) for y in b[i+1:] if x>y]       # x before y by images, after by number
def shifts(a,lo=3,hi=39,skip=()):
    r=[k for k in range(lo-min(a),hi-max(a)+1)]; return [k for k in r if not any(x+k in skip for x in a)]
