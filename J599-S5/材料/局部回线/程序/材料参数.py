from pathlib import Path
import numpy as np,json,sys,time,os,math
root=Path(__file__).resolve().parents[1]
config=json.loads((root/'参考/子模型.json').read_text())
B,S=config['contact'],config['shell']
data=root/'参考';build=root/'计算';result=root/'记录';samples=root/'样本';out=root/'力表'
for k in (build,result,samples,out):k.mkdir(parents=True,exist_ok=True)
def dump(file,v):
    tmp=file.with_name(file.name+'.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)
trapz=getattr(np,'trapezoid',None) or np.trapz
