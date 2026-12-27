from pathlib import Path
import sys,json,os,base64
p=Path(__file__).resolve().parent
home=p.parents[1]
source=home/'构建/mesh'
def textfile(name):return (source/name).read_text()
def uri(b):return base64.b64encode(b).decode()
pics={f.stem:'data:image/webp;base64,'+uri(f.read_bytes()) for f in (home/'构建/无显卡').glob('*.webp')}
metadata={k:json.loads(textfile(k+'.json'))for k in ['ring','lip']}
metadata.update(parts=json.loads(textfile('atlas.json')),backup=pics)
page=(p/'模板.html').read_text().replace('__BYTES__',uri((source/'atlas.bin.gz').read_bytes())).replace('__METADATA__',json.dumps(metadata,ensure_ascii=False,separators=(',',':'))).replace('__CODE__',(home/'构建/view.js').read_text())
licenses='\n'.join((home/'视图'/p).read_text() for p in ('three-license.txt','fflate-license.txt'))
page=page.replace('</body>', '<!--'+licenses+'-->\n</body>')
(home/'视图/J599.html').write_text(page)
print(len(page),len(pics))
