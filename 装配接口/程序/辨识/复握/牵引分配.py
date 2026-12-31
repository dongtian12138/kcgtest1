"""Use one measured friction-circle budget in the verification pulse.
The ordinary servo, closure reference for a renewed grip, independent
qualification, rate caps and hardware limits remain in place. The pulse
target is fixed by measured axial effort and the existing proof requirement.
No actual connector pose or contact load enters this request.
"""
import sys,os,shutil,datetime,ctypes,json
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import sha,read,once,table,run
def radial(src):
    s=once(src,'inline thread_local bool fresh_proof=false;','''inline thread_local bool fresh_proof=false;
inline thread_local double reference_torque=0.,bridge_uncertainty=0.;''')
    s=once(s,'                if(flat_finish && fresh_proof && (turn||x.proof))nominal=19.6;',
        '''                if(flat_finish && fresh_proof){
                    if(turn)nominal=19.6;
                    if(x.proof){
                        // Equal tangential effort and RMS of individual
                        // axial reactions. No assumed support by grooves.
                        const double tangential=reference_torque/(3.*radius*.001);
                        const double z2=dot(e.axial,e.axial)/3.;
                        nominal=std::min(normal_cap,std::sqrt(tangential*tangential+z2)/mu+
                                         bridge_uncertainty/.120);
                    }
                }''')
    return s
def prepare(code):
    key='                load_report=reg.update(rcv);'
    return once(code,key,'''                // Same work and rotation-noise allowance as high_work,
                // using the original planned 3.75 degree stroke.
                tripod::reference_torque=(.55+3.*reference.sm)*(1.+.20/transfer_j::stroke);
                tripod::bridge_uncertainty=bridge.band();
'''+key)
def launch(d,v):
    tag='A_L09';src=d/'保持夹持/A';old=src/'模型';target=d/'牵引分配/A';m=target/'模型'
    assert not m.exists()and shutil.disk_usage(d).free>312*2**30
    summary=read(v/'余隙/最后一抓.json')
    assert summary['through_coast']==19443 and not summary['records'][-1]['mechanical']
    assert summary['records'][-1]['stages']['258']['stop_min_N']>0
    a=read(src/'build.json');assert a['same_reference']==sha(here/'保持夹持.py')
    assert all(sha(old/k)==q for k,q in a['source'].items())
    shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    for k,fn in [('control/load_guard.hpp',radial),('finish/continuous.cpp',prepare)]:
        f=m/k;f.write_text(fn(f.read_text()))
        a['source'][k]=a['changes'][k]=sha(f)
    a.update(pulse_budget=sha(Path(__file__)),parent_same=sha(src/'build.json'))
    (target/'build.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
    record=dict(version=sha(Path(__file__)),tag=tag,station=253,prior=sha(src/tag/'receipt.json'),build=sha(target/'build.json'),
         registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),origin=sha(v/'余隙/最后一抓.json'),
         policy='Use measured RMS axial load and bridge margin to size available traction at the existing work threshold.',
         criterion='require full grip transfer, same motion until probe, independent stable force after real withdrawal and no new protection or flange contact',
         scored=False)
    with (v/'余隙/牵引登记.json').open('x')as out:json.dump(record,out,indent=1);out.write('\n')
    os.chdir(m);run(m,d/'低载复证/A/来源'/tag,target/tag,253)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('native flush')
    print(table(target/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;launch(*[Path(k).resolve()for k in sys.argv[1:]])
