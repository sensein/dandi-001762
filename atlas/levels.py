"""Order decided December 27, 2026: eight groups moved, tracer 54/55 and Nissl 73/74 by number. Cutting level of every piece. Levels come from the Nissl/tracer comparison (nf.py), piece size and the numbering; the template is NOT used here."""
F={**{n:n for n in range(1,40)},40:40,41:41}
F.update({s:40+i for i,s in enumerate([42,43,44,45,46,47,48,49,51,50,52,53,54,55])})      # cerebrum; 54 and 55 by number (weak evidence)
Fh={s:40+i for i,s in enumerate([40,41,56,57,58,60,59,61,62,63,66,64,65,67])}             # hindbrain
Fh.update({68:49,69:50,70:51,71:52,72:53})                                                 # medulla, same planes as the cerebellum pieces
N={n:n for n in range(1,41)}
N.update({s:40+i for i,s in enumerate([40,42,41,44,43,48,49,50,52,51,55,53,54,56,45,46,47,57])})
Nh={s:40+i for i,s in enumerate([40,58,59,60,61,62,63,64,65,66,69,67,68,70,71])}; Nh.update({72:49,73:50,74:51})
def level(series,sec,piece): return ({'F':Fh,'N':Nh} if piece=='H' else {'F':F,'N':N})[series][sec]
def region(series,sec,piece):
    """what a hindbrain piece holds: H both, B brainstem only, C cerebellum only"""
    if piece!='H': return piece
    B,C=({40,41,56,57,68,69,70,71,72},{63,64,65,66,67}) if series=='F' else ({40,58,59,60,61,72,73,74},{66,67,68,69,70,71})
    return 'B' if sec in B else 'C' if sec in C else 'H'
