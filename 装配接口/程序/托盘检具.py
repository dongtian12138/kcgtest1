"""Compare the shoulder verification region on the same captured depth image.
The fitting algorithm and all acceptance thresholds remain unchanged.
"""
from pathlib import Path
import sys,numpy as np,json,types
src=Path(sys.argv[1]);folder=Path(sys.argv[2])
sys.path[:0]=[str(src),str(src/'finish')]
from twin import tray
base=Path(__file__).resolve().parents[1]
p=folder/'pickup/depth.npz'
d=np.load(p,allow_pickle=False);z,r,c=[d['tray_'+k]for k in ('z','rays','matrix')]
xyz=np.where(np.isfinite(z),z,np.nan)[...,None]*(r@c[:3,:3].T)+c[:3,3]
ref=tray.estimate(xyz,c[:3,3])
print('control',ref)
m={}
text=(src/'twin/tray.py').read_text()
# Comparand is the pre-patch B4 module supplied locally by the owner.
for a,b in [(23.,26.8),(24.46,28.26)]:
    code=text[text.index('def estimate('):text.index('def bundle(')].replace('band(23.0, 26.8)',f'band({a}, {b})')
    namespace=vars(tray).copy()
    exec(compile(code,'<estimate>','exec'),namespace)
    t=namespace['estimate'](xyz,c[:3,3])
    m[str((a,b))]=t
    print(a,b,t)
(base/'验证/托盘同图对照.json').write_text(json.dumps(m,default=lambda v:v.tolist(),indent=2,ensure_ascii=False))
