from pathlib import Path
import os,subprocess as sp,base64,json,shutil
import numpy as np
from te38999 import config,data
from te38999.gauge import Clearance
from te38999.helix import h
root=data.parent;view=root/'视图';mesh=root/'构建/mesh';src=Path(__file__).resolve().parent
deps=Path(os.environ.get('M3_NODE_MODULES',str(src/'node_modules')))
js=mesh/'inspector.js'
sp.run([str(deps/'.bin/esbuild'),str(src/'检视.js'),'--minify','--bundle','--legal-comments=inline','--outfile='+str(js)],env={**os.environ,'NODE_PATH':str(deps)},check=True)
for p in ('three','fflate'):shutil.copyfile(deps/p/'LICENSE',view/(p+'-license.txt'))
g=Clearance();s=config['shell'];ref=g.intervals(0)[2][1]
ang=120+np.rad2deg((s['shoulder']-ref)/h)
# Illustrate an initial push on the first (short) face, free rotation through
# backlash, followed by contact on the opposite face. Preview only.
lead=config['thread']['lead'];first=s['shoulder']-lead;handoff=8.24
psi0=np.deg2rad(ang-360)
assert abs(g.first(psi0)-first-g.backlash)<1.e-8
gaps=[]
for x in np.unique(np.r_[np.linspace(first,s['shoulder'],7201),handoff-g.backlash,handoff]):
    theta=np.deg2rad(ang-360*(s['shoulder']-x)/lead)
    D=min(x+g.backlash,handoff) if x<handoff else x
    gap=g.signed(D,theta);gaps.append(gap)
    assert gap>=-1.e-8,(D,theta,gap)
    if x<=handoff-g.backlash or x>=handoff:assert abs(gap)<1.e-8
(root/'验证/几何/预览牙面.json').write_text(json.dumps(dict(start_angle_deg=ang-360,first_touch_mm=first+g.backlash,example_flank_change_mm=handoff,lash_mm=g.backlash,n=len(gaps),min_signed_section_mm=min(gaps),max_signed_section_mm=max(gaps)),indent=2))
meta=json.loads((mesh/'atlas.json').read_text());meta.update(stopAngle=ang,backlash=g.backlash,illustrativeTransfer=handoff)
html=(src/'模型页.html').read_text()
app=js.read_text().replace('</script','<\\/script')
out=html.replace('@@JS@@',app).replace('@@META@@',json.dumps(meta,separators=(',',':'),ensure_ascii=False)).replace('@@MESH@@',base64.b64encode((mesh/'atlas.bin.gz').read_bytes()).decode('ascii'))
dest=view/'M3_结构与装配.html'
dest.write_text(out)
print(dest.name,dest.stat().st_size,'angle',ang)
