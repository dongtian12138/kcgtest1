from pathlib import Path
import os,base64,subprocess as sp
p=Path(__file__).resolve().parent
root=p.parents[1];src=root/'构建/回放'
node=Path(os.environ.get('J599_NODE_MODULES',str(root.parent/'J599-R2/程序/view/node_modules')))
f=src/'app.js';sp.run([str(node/'.bin/esbuild'),str(p/'地面.js'),'--bundle','--legal-comments=inline','--minify','--outfile='+str(f)],check=True,env={**os.environ,'NODE_PATH':str(node)})
html=(p/'壳体页.html').read_text().replace('@@META@@',(src/'meta.json').read_text()).replace('@@DATA@@',base64.b64encode((src/'raw.gz').read_bytes()).decode()).replace('@@APP@@',f.read_text().replace('</script','<\\/script'))
out=root/'三指地面回放.html';out.write_text(html)
print(out.name,out.stat().st_size)
