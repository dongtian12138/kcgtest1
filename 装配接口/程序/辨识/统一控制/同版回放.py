"""Add an isolated local playback for each controller, with a direct
link back to the matching dashboard panel. Mesh files remain local."""
from pathlib import Path
import sys,os,json,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'复握'))
from 地面回放 import render
def edit(f,v):
    code=Path(f).read_text()
    src='装配对照.html'
    title={'V7':'V7 原协议','V8':'V8 统一参数','V9':'V9 顺序复证','V10':'V10 统一扇区'}[v]
    assert src in code and '地面复握'in code
    code=code.replace('地面复握',title)
    if f.suffix=='.js':
        code=code.replace('装配对照.html?case=',f'../统一验证.html?version={v}&case=')
    else:code=code.replace('装配对照.html',f'../统一验证.html?version={v}')
    assert src not in code
    f.write_text(code)
def main(w,L,U,v,tag):
    e=U/v/'新策略/联试整程';o=here.parents[2]/'验证/同版地面'/v/'地面'
    s=w/'交付件/同版地面'/v
    render(L,e,w/'交付件/校正双环境',o,s,tag)
    for f in [s/'实手回放.html',s/'回放数据/装配.js']:edit(f,v)
if __name__=='__main__':assert __debug__;main(*[Path(p).resolve()for p in sys.argv[1:4]],*sys.argv[4:])
