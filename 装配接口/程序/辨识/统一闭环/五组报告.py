"""Offline viewer for source-checked runs, no network or external fonts."""
from 数据汇读 import *
def page(data,local=False):
    text=(HERE/'五组页面.in').read_text()
    def trim(v):
        if isinstance(v,float):return round(v,7)
        if isinstance(v,list):return list(map(trim,v))
        if isinstance(v,dict):return {k:trim(x)for k,x in v.items()}
        return v
    r=json.dumps(trim(dict(data,local=local)),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return text.replace('_EVIDENCE_',r.replace('</','<\\/'))
def render(v):
    x=collect(v)
    dest=W/'交付件/同版地面'/v
    assert (dest/'实手回放.html').is_file()
    (dest/'五组验证.html').write_text(page(x,True))
    (BASE.parent/v/'五组验证.html').write_text(page(x,False))
if __name__=='__main__':assert __debug__;render(sys.argv[1])
