"""Evaluate the nominal loading curves for a coaxial assembly as a material
sensitivity study. Do not change any model parameter, command or grade."""
from pathlib import Path
import csv,sys,os,json,hashlib,argparse
import numpy as np
from 整程 import base,read,sha
sys.path.insert(0,str(base))
from 接口几何 import Model
def cal(out):
    params=[read(base/'参量'/(k+'对照.json'))for k in ['软','硬']]
    cases=[('较软',params[0]),('标称',dict(G_lip=1.,G_ring=1.)),('较硬',params[1])]
    levels=[14.4,14.585367160794647,14.605,14.8,15.0114]
    rows=[];stamps={}
    for v in ['A','B','C','TE']:
        model=Model(v,sample=v!='TE');shell=model.S
        barrel=model.model/'力学/seal_ring.csv';face=model.model/'力学'/('lip_'+model.tag+'.csv')
        x,y=[np.loadtxt(f,delimiter=',',skiprows=1)for f in [face,barrel]]
        assert abs(shell['seal_initial']-y[0,0])<1.e-8 and shell['shoulder']==levels[-1]
        assert np.isclose(x[-1,0],shell['shoulder'])and np.isclose(y[-1,0],shell['shoulder'])
        # Repeat the same fixed table resolutions used in the physics header.
        a=np.linspace(y[0,0],y[-1,0],401);ring=np.interp(a,y[:,0],y[:,1])
        b=np.linspace(x[0,0],x[-1,0],len(x));lips=np.interp(b,x[:,0],x[:,1])
        for d in levels:
            for label,p in cases:
                gl=float(p['G_lip']);gr=float(p['G_ring'])
                f=gl*128*float(np.interp(d,b,lips,left=0.));g=gr*float(np.interp(d,a,ring,left=0.))
                rows.append(dict(配置=v,深度mm=round(d,9),材料对照=label,孔周剪切模量MPa=gl,周边剪切模量MPa=gr,
                                 孔周凸台合计N=f,周边密封圈N=g,两项静态合计N=f+g))
        stamps[v]=dict(lip=sha(face),peripheral=sha(barrel),spec=sha(model.model/'spec.json'))
    out.mkdir(parents=True,exist_ok=True);dest=out/'同轴密封参考.csv'
    with dest.open('w',encoding='utf-8-sig',newline='')as f:
        a=csv.DictWriter(f,list(rows[0].keys()),lineterminator='\n');a.writeheader();a.writerows(rows)
    s=dict(inputs=stamps,program=sha(Path(__file__)),out=sha(dest),points=len(rows),scope='coaxial monotonic loading, no dynamics, no pin friction, no EMI, not a new score')
    (out/'密封来源.json').write_text(json.dumps(s,indent=1,ensure_ascii=False)+'\n')
    print('evaluated',len(rows),'coaxial support points')
if __name__=='__main__':
    if not __debug__:raise SystemExit('do not disable checks')
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);cal(p.parse_args().out)
