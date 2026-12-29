"""Build a private *local* contact sheet. Reference images remain untouched on disk."""
from pathlib import Path
import json,os,shutil
root=Path(__file__).resolve().parents[2]
d=root/'私有比对';d.mkdir(exist_ok=True)
f=Path(os.environ.get('J599_LOCAL_PHOTOS',root.parent/'样件原图'))
data=[]
for n,(w,h,x0,y0,x1,y1)in enumerate([(2296,4080,476,1342,2026,2908),(4080,2296,712,459,2792,2260),(4080,2296,753,275,2680,1968),(4080,2296,1100,356,2830,2098),(2274,1280,265,363,2212,1114),(2296,4080,256,114,1970,3464)],1):
    raw=f/(str(n)+'.jpg')
    assert raw.is_file()
    target='model'+str(n)+'.png';shutil.copyfile(root/'构建/比对'/target,d/target)
    data.append(dict(image=os.path.relpath(raw,d),cad=target,w=w,h=h,x0=x0,y0=y0,cw=x1-x0,ch=y1-y0))
template=(Path(__file__).with_name('同视角模板.html')).read_text()
(d/'样件六图核对.html').write_text(template.replace('@@VIEWS@@',json.dumps(data,ensure_ascii=False)))
