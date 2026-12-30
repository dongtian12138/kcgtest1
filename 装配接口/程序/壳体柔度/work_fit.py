"""Check whether treating the working flanks as independent sites is adequate.

The fitted coefficients come ONLY from the 150.127 and 338.127 degree
reference cases. The two other poses are predictions and never enter the fit.
No robot, pass or force-peak record is read.
"""
from pathlib import Path
import csv,hashlib,math,json,argparse
import numpy as np
base=Path(__file__).resolve().parents[2]/'验证/压力/壳体'
def read(p):return json.loads(p.read_text())
def write(p,d):
    if p.suffix=='.json':p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');return
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(d[0]),lineterminator='\n');w.writeheader();w.writerows(d)
def extract(root,held,level='fine'):
    data=read(root/'工作牙载荷.json')
    d=data['loads'];expected=[211.271,281.733]if held else[150.127,338.127]
    assert [x['angle_after_engagement_deg']for x in d]==expected
    quad=read(root/'积分收敛.json')
    z={}
    for item in quad:
        tag,level0,component,angle=[item[k]for k in ('model','level','component','angle')]
        dense=item['dense'];assert dense['minimum_direction_cosine']>.99 and dense['moment_defect_Nmm']<1.e-4
        z[tag,level0,component,angle]=dense
    assert len(z)==len(quad)==16
    result=[]
    for family in ['J599','TE']:
        for shape,w in [('patches',.3),('uniform',0.)]:
            for j,a in enumerate(expected):
                case=d[j];forces=np.array([v['fraction']for v in case['contacts']]);assert len(forces)==case['pair_count']
                assert abs(sum(forces)-1)<1.e-10 and min(forces)>0
                n=1/(forces@forces);k0=case['reference_K_N_mm'];assert abs(k0/n-8e4/12.)<1.e-8
                qs=[v for v in data['solves']if (v['model'],v['mesh'],v['case'],v['sigma_mm'])==(family,level,j,w)]
                assert len(qs)==2 and {x['component']for x in qs}=={'S20_housing','P26_coupling_ring'}
                compliance=sum(x['compliance_mm_N']for x in qs);assert compliance>0
                A=[x['loads']for x in qs];net=[x['net_N'][2]for x in A]
                assert abs(sum(net))<1.e-9
                beta=abs(net[0]);assert .86<beta<.87
                if w:
                    assert abs(beta-case['axial_N_per_unit'])<1.e-10
                else:
                    for u in qs:assert z[family,level,u['component'],a]==u['loads']
                result.append(dict(model=family,mesh=level,pressure=shape,phi=a,sites=len(forces),effective_sites=float(n),beta=beta,
                    FE_K_N_mm=1/compliance,nominal_K_N_mm=k0,nominal_error=k0*compliance-1.))
    return result
def fit(d):
    groups=[]
    for family in ('J599','TE'):
        for mode in ('patches','uniform','both'):
            q=[x for x in d if x['model']==family and mode in ('both',x['pressure'])]
            assert sorted(set(x['phi']for x in q))==[150.127,338.127]
            X=np.array([[1./v['effective_sites'],v['beta']**2]for v in q])
            y=np.array([1./v['FE_K_N_mm']for v in q])
            a,b=np.linalg.lstsq(X,y,rcond=None)[0]
            assert min(a,b)>0
            c=(X[:,1]@(y-X[:,0]*(12./8.e4)))/(X[:,1]@X[:,1]);assert c>0
            groups.append(dict(model=family,pressure=mode,reference_points=len(y),site_K_N_mm=1/a,shell_K_N_mm=1/b,
                single_param_shell_K_N_mm=1/c))
    return groups
def evaluate(row,model):
    pred=1./(1./(model['site_K_N_mm']*row['effective_sites'])+row['beta']**2/model['shell_K_N_mm'])
    one=1./(1./row['nominal_K_N_mm']+row['beta']**2/model['single_param_shell_K_N_mm'])
    return dict(K_N_mm=pred,relative_error=pred/row['FE_K_N_mm']-1.,fixed_N_mm=one,fixed_relative_error=one/row['FE_K_N_mm']-1.)
def run(folder,held=None,level='fine'):
    ref=extract(folder,False)
    models=fit(ref)
    if held is None:
        write(folder/'两位置拟合.csv',models)
        print('reference only',len(ref),'rows',len(models),'fits');return
    f=folder/'两位置拟合.csv';assert f.is_file()
    with f.open(encoding='utf-8-sig')as fp:u=list(csv.DictReader(fp))
    assert len(models)==len(u) and all(abs(g[t]-float(v[t]))<1.e-8 for g,v in zip(models,u)for t in ('shell_K_N_mm','site_K_N_mm','single_param_shell_K_N_mm'))
    data=extract(held,True,level);summary=[];rows=[]
    for sample in data:
        x=sample.copy()
        for label,mode in [('shape',x['pressure']),('common','both')]:
            candidate,=[m for m in models if m['model']==x['model'] and m['pressure']==mode]
            x.update({label+'_'+k:v for k,v in evaluate(sample,candidate).items()})
        rows.append(x)
    for family in ('J599','TE','both'):
        valid=[x for x in rows if x['model']==family or family=='both']
        for t in ['nominal_error','common_relative_error','shape_relative_error','common_fixed_relative_error','shape_fixed_relative_error']:
            v=np.array([abs(x[t])for x in valid])
            summary.append(dict(family=family,metric=t,mean_abs=float(v.mean()),max_abs=float(max(v)),n=len(v)))
    write(held/('预测_'+level+'.csv'),rows);write(held/('误差_'+level+'.csv'),summary)
    print(summary[-5:])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ref',type=Path,default=base);ap.add_argument('--held',type=Path)
    ap.add_argument('--level',choices=['medium','fine'],default='fine')
    x=ap.parse_args();run(x.ref,x.held,x.level)
