"""The observed sample has no plug pins. A and B bracket the unknown receptacle.
C is the operational counterpart, with a pin-set lip and the matching socket set.
"""
from .spec import data
import json

codes=('A','B','C')
suffixes=dict(A='',B='_socket_metal',C='_full')
pairs=dict(A=0,B=0,C=128)
empty_plug_seal=('P26_lip','P26_seal_support')
def parts_for(code):
    if code not in codes:raise ValueError(code)
    read=lambda f:json.loads((data/f).read_text())
    parts=read('parts.json')
    if code in 'BC':
        parts+=read('备选/插孔.json')
    if code=='C':
        parts=[p for p in parts if p['name']not in empty_plug_seal]+read('备选/插针.json')
    assert len({p['name'] for p in parts})==len(parts)
    assert sum(p['count']*len(p['xyz']) for p in parts)=={'A':441,'B':1209,'C':1337}[code]
    return parts
