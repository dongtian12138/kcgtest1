"""Test the same end-step residual control during pickup and key search
as in tightening. Check trial load on the first closing step separately.
Does not change any robot controller or environment."""
from pathlib import Path
import argparse,tempfile,shutil,os,json,sys
from 整程 import sha,read
from 止推校正 import once
def adapt(source,dest,closure):
    j=read(source/'model_provenance.json')
    assert j['axial_bearing']['resolve']and 'prestep_axial'not in j
    assert dest.resolve()!=source.resolve()and not dest.exists()
    f=(source/'finish/plant.hpp').read_text()
    c=(source/'physics/coupling.hpp').read_text()
    a=f.index('    std::vector<double> hess,ma,rhs,step_delta,jar,draw,dx;')
    b=f.index('    void solve(bool compact)',a)
    method=f[a:b].replace('inside.thrust','first')
    assert 'inside.'not in method
    header='''// The same final-iterate correction as in the mounted model.
struct FreeBearingBalance {
    mjModel* m=nullptr;
    mjData* d=nullptr;
    int first=0,elastic_start=0;
'''+method+'''    void process(mjModel* mod,mjData* live,int i,int stop){
        m=mod;d=live;first=i;elastic_start=stop;
        balanced_step();
    }
};
'''
    c=once(c,'struct Inside {',header+'struct Inside {')
    c=once(c,'        mj_step2(m,d);','''        static thread_local FreeBearingBalance closure;
        closure.process(m,d,thrust,end);''')
    if closure:
        # A start-of-step gap may shut inside this step. Tangential response
        # vanishes when the solved normal force is zero. Preserve its history
        # only across genuinely loaded steps.
        c=once(c,'gap,gap>0.?0.:bearing_mu,.00065);','gap,bearing_mu,.00065);')
    p=dest.parent;p.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=p)as tmp:
        folder=Path(tmp)/'out';shutil.copytree(source,folder,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc','*.so'))
        (folder/'bin').mkdir()
        file='physics/coupling.hpp';(folder/file).write_text(c);j['diff'][file]['output']=sha(folder/file)
        j['prestep_axial']=dict(before=sha(source/'model_provenance.json'),solver=sha(Path(__file__)),closing_friction=closure,polish=True)
        (folder/'model_provenance.json').write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        for name in (a for a in folder.rglob('*')if a.is_file()and a.name not in ('model_provenance.json','coupling.hpp')):
            assert sha(name)==sha(source/name.relative_to(folder))
        folder.rename(dest)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--closing-friction',action='store_true');a=p.parse_args();adapt(a.source.resolve(),a.dest.resolve(),a.closing_friction)
