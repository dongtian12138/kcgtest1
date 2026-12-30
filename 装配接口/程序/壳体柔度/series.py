"""Isolated, reversible sensitivity to the common compliance of the two shells.
The original controller and scoring logic are unaffected.
"""
from pathlib import Path
import os,shutil,json,hashlib,argparse,csv
base=Path(__file__).resolve().parents[2];h=Path(__file__).with_suffix('.hpp')
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def make(source,dest,mode):
    a=source.resolve(strict=True);b=dest.resolve()
    assert not b.exists()and not b.is_relative_to(a) and shutil.disk_usage(b.parent).free>308*2**30
    fs=base/'验证/压力/壳体/两位置拟合.csv'
    pre=a/'model_provenance.json';doc=json.loads(pre.read_text())
    assert 'force_balance'in doc and 'shell_response'not in doc
    fam='TE' if doc['target']=='TE'else 'J599'
    with fs.open(encoding='utf-8-sig')as fp:params,=[x for x in csv.DictReader(fp)if x['model']==fam and x['pressure']==mode]
    point,body=[float(params[k])for k in ('site_K_N_mm','shell_K_N_mm')]
    assert point>0 and body>0
    if any(k in doc for k in ['shell_response','rig_counterfactual']):raise ValueError('need unmodified reference')
    text=(a/'finish/plant.hpp').read_text();assert sha(a/'finish/plant.hpp')==doc['diff']['finish/plant.hpp']['output']
    def swap(x,y):
        nonlocal text
        if text.count(x)!=1:raise ValueError(x,text.count(x))
        text=text.replace(x,y)
    swap('    void metal_rows(){','    #define J35_SHARED_SHELL\n'+h.read_text().replace('J35_SITE_RATE',format(point,'.17g')).replace('J35_BODY_RATE',format(body,'.17g'))+'    void metal_rows(){')
    swap('(flank?80000.:150000.);','(flank?turn_rate:150000.);')
    swap('            const double scale=flank?', '''
            const auto normal=map3(sock.r,{0.,0.,1.});
            beta[i]=flank?mju_dot3(normal.data(),z.frame):0.;
            const double scale=flank?''')
    swap('        for(int iter=0;iter<max_iter;++iter){','''        Axial eq;
        for(int iter=0;iter<max_iter;++iter){''')
    swap('            double sum=0.;\n            for(int i=inside.end;i<elastic_start;++i){','''            double response=0.;
            for(int i=inside.end;i<elastic_start;++i)response+=beta[i]*beta[i]*point_rate/shell_rate;
            double total=eq.update(axial_resultant_N(),response);
            double sum=0.;
            for(int i=inside.end;i<elastic_start;++i){''')
    swap('const double want=aref0[i]-z.friction[0]', '''const double lift=(1000.*point_rate/shell_rate)*beta[i]*total*d->efc_R[j];
                const double want=aref0[i]-lift-z.friction[0]''')
    swap('const double margin=jac_acc[j]-aref0[i]-z.friction[0]', '''const double margin=jac_acc[j]-aref0[i]+lift-z.friction[0]''')
    swap('sum+=.001*std::abs(delta)*d->efc_D[j];','''sum+=.001*std::abs(delta)*d->efc_D[j]+
                    (1.-eq.scale)*std::abs(beta[i]*eq.residual)*(point_rate/shell_rate);''')
    swap('const double K=flank?8.e7:1.5e8;','const double K=flank?turn_rate*1000.:1.5e8;')
    swap('            for(int i=inside.end;i<elastic_start;i++){\n                const auto& z=d->contact[i];auto j=z.efc_address;', '''            const double shared=axial_resultant_N()/shell_rate;
            for(int i=inside.end;i<elastic_start;i++){
                const auto& z=d->contact[i];auto j=z.efc_address;''')
    swap('ideal=max(0.,-K*g-C*','ideal=max(0.,-K*(g+beta[i]*shared)-C*')
    shutil.copytree(a,b,ignore=shutil.ignore_patterns('bin','*.so','*.o','*.log','__pycache__'))
    f=b/'finish/plant.hpp';f.write_text(text)
    doc['diff']['finish/plant.hpp']['output']=sha(f);doc['metal_law']['thread_N_per_mm_per_turn']=12*point
    for part in ('control','challenge','branch'):
        assert all(sha(x)==sha(a/x.relative_to(b))for x in (b/part).rglob('*')if x.is_file())
    doc['shell_response']=dict(reference=sha(pre),profile=mode,point_N_mm=point,axial_N_mm=body,fit_sha=sha(fs),code=sha(h),generator=sha(Path(__file__)))
    for name,z in doc['diff'].items():
        if z['output']:assert sha(b/name)==z['output'],name
    (b/'model_provenance.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(fam,mode,round(point),round(body),sha(f))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--mode',choices=['patches','uniform','both'],default='both');q=p.parse_args();make(q.source,q.dest,q.mode)
