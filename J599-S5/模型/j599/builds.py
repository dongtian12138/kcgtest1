"""A 为两端空孔样件。B 仅插座装孔，C 两端安装 128 对金属接触件。"""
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
    assert sum(p['count']*len(p['xyz']) for p in parts)=={'A':441,'B':953,'C':1081}[code]
    return parts
