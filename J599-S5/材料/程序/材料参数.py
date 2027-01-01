"""独立子模型。S5 采用 mm、N、MPa，材料与隐藏尺寸是候选工作点。"""
from pathlib import Path
import json,math,os
import numpy as np
root=Path(__file__).resolve().parents[1]
config=json.loads((root/'输入/子模型.json').read_text())
S,B,M=(config[k] for k in ('shell','contact','material'))
cad=root/'CAD';data=root/'力学';result=root/'验证';build=root/'计算';geo=root/'几何'
for d in (cad,cad/'components',data,result,build,geo):d.mkdir(parents=True,exist_ok=True)
def dump(path,info):path.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def profile(crest=S['band_crest_mm']):
    # Retain the short formed nose at 8.12–8.232 mm and the heel at 13.488.
    # Reparameterise the remaining two slopes separately, retaining their radial ordinates.
    p=np.array(S['band_profile_s4_mm'])
    a=p[1,0];c=p[p[:,1].argmax(),0];b=p[-1,0]
    assert a<crest<b and b==S['band_heel_mm']
    p[1:,0]=np.interp(p[1:,0],[a,c,b],[a,crest,b])
    assert np.all(np.diff(p[:,0])>0) and p[0,0]>S['key_rear']
    assert abs(np.diff(p[:,1])/np.diff(p[:,0])).max()<1.
    return p
def tag(crest,t):
    return 'shield_%05d_%03d'%(round(crest*1000),round(t*1000))
def profstep(crest,t):
    return cad/'Shield_tab.step' if (crest,t)==(S['band_crest_mm'],S['band_thickness']) else build/(tag(crest,t)+'.step')
def leafstep(t):return cad/('Leaf_free_%03d.step'%round(t*1000))
