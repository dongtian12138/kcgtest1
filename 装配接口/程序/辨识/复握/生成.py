"""Build an isolated L confirmation controller. Validated plant and L scoring
remain immutable. No trial number, station or ground-truth signal selects
a motion. A single additional grasp must prove work and unload cleanly.
"""
from pathlib import Path
import sys,os,json,shutil,hashlib,subprocess as sp
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整程 import sha,read,base
from 几何 import prepare,once
from 转速预算 import revise
def logic(s):
    # The same measured load line as in the paired short test.
    s=revise(s,'soft')
    s='''using DepthFn=int(*)(const double*,const double*,const double*,const double*,int,double);
static thread_local DepthFn depth_camera=nullptr;
extern "C" void install_depth(DepthFn f){depth_camera=f;}
'''+s
    key='    for(int j=at;j<count;j++){'
    s=once(s,key,'''    // defer the first permission until a second independent grip
    std::ofstream decisions(std::string(log)+".regrasp");
    decisions<<"open,turn,original,repeat,valid,balanced,work,ambiguous,views,release\\n";
    int verification=-1,views=-2;
    std::vector<double> scheduled;
'''+key+'''
        if(verification>=0 && j==verification+6 && !torqued)
            throw std::runtime_error("transfer inconclusive");
        const bool flat=verification>=0 && j>=verification-3 && j<=verification+5;
        tripod::flat_finish=flat;''')
    # Do not bias the preceding touch-height estimate or replace a guard recovery.
    key='                if(mark.phase==2. && reg.off_crown){'
    s=once(s,key,'''                if(flat && j==verification-3 && mark.phase==2. && !reg.off_crown && mark.high)
                    mark.chosen=26.6;
'''+key)
    s=once(s,'double(mark.high),double(bridge.bad||tripod::saturated(daq.digital))',
           'double(mark.high && !flat),double(bridge.bad||tripod::saturated(daq.digital))')
    s=once(s,'const double thrust=mode==6?(support?24.:r[3]):0.;',
            'const double thrust=mode==6?(support?(j==verification?5.:24.):r[3]):0.;')
    key='        const bool close=clamp.enabled;'
    s=once(s,key,'''        if(j==verification && (mode!=6 || r[2]<0. || !mark.high || mark.chosen!=26.6))
            throw std::runtime_error("transfer inconclusive");
'''+key)
    key='            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);'
    s=once(s,key,'''            // Acquire only while the hand is open. Leave 0.5 seconds of
            // the existing quiet interval before acting on the depth result.
            if(open_test && verification>=0 && j==verification+5 && i+1==N-p.sys.hz/2){
                if(!depth_camera)throw std::runtime_error("no registered optical channel");
                views=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,j,d->time);
                if(views<0)throw std::runtime_error("optical reconstruction failed");
            }
'''+key)
    key='            if(ok)torqued=true;\n            else if(j>=count-10)torqued=false;'
    s=once(s,key,'''            // Leave both original logs intact. A first positive vote is
            // required. The repeated proof is a fresh grip and full measured
            // transfer, not a relabelled lever sign on the first stroke.
            const bool retry=verification>=0 && release.station==verification;
            const bool second=retry && valid && robust && !ambiguous && work &&
                              !altered_probe && !reject_traction && !uncertain && views==1;
            decisions<<j<<','<<release.station<<','<<ok<<','<<retry<<','<<valid<<','<<robust
                    <<','<<work<<','<<ambiguous<<','<<views<<','<<second<<std::endl;
            if(ok && verification<0){
                if(j+16>=count-10 || !valid || !robust || reg.active || bridge.bad)
                    throw std::runtime_error("transfer inconclusive");
                verification=j+10;
                scheduled.assign(table,table+count*COL);
                double* v=scheduled.data()+verification*COL;
                constexpr double span=12.+5.5;
                if(v[0]!=6. || v[2]<span || scheduled[(j+3)*COL+7]<span)
                    throw std::runtime_error("transfer inconclusive");
                v[1]*=std::sqrt(span/v[2]);v[2]=span;
                table=scheduled.data();
                release.passed=false;torqued=false;
            }else if(retry){
                release.passed=second;
                torqued=second;
            }else if(ok || j>=count-10){
                release.passed=false;torqued=false;
            }''')
    return s
def generate(L,m,d):
    assert not d.exists() and not d.is_relative_to(m) and not d.is_relative_to(L)
    assert shutil.disk_usage(d.parent).free>310*2**30
    shutil.copytree(m,d,ignore=shutil.ignore_patterns('bin','__pycache__','*.so','*.pyc','*.o','*.log'))
    root=d/'finish';g=d/'control/load_guard.hpp'
    guard=once(g.read_text(),'namespace tripod {','namespace tripod {\ninline thread_local bool flat_finish=false;')
    guard=once(guard,'const double allowance=x.late?26.2:27.6;','const double allowance=(x.late||flat_finish)?26.2:27.6;')
    guard=once(guard,'nominal=light+motion*(nominal-light);','nominal=flat_finish?light:light+motion*(nominal-light);')
    g.write_text(guard)
    (root/'continuous.cpp').write_text(logic((m/'finish/continuous.cpp').read_text()))
    prepare(m,root)
    for k in [here/'光学接口.py',here.parent/'并行/视觉止口.py',here.parent/'后环测高.py',here.parent/'整程.py']:
        shutil.copyfile(k,root/k.name)
    shutil.copyfile(L/'条件/协议.json',root/'protocol.json')
    # Extra host functions are linked only in this private build.
    f=root/'native.py'
    code=once(f.read_text(),'    tag=hashlib.sha256(repr(args).encode())','''    cuda=Path(shutil.which("nvcc")).resolve().parents[1]/"lib64"
    args.extend([str(src/'overlap.o'),'-L'+str(cuda),'-Wl,-rpath,'+str(cuda),'-lcudart'])
    tag=hashlib.sha256(repr(args).encode())
    tag.update((src/'overlap.o').read_bytes())''')
    f.write_text(code)
    f=root/'drive.py'
    f.write_text(once(f.read_text(),"    rc=F(m._address",'''    from 光学接口 import install
    sensor_handle=install(code,m,source.parent,Path(os.environ['J35_CAMERA_LOG']))
    rc=F(m._address'''))
    diffs={};manifest={}
    for x in sorted(d.rglob('*')):
        if not x.is_file():continue
        k=x.relative_to(d).as_posix();v=sha(x);manifest[k]=v
        if not (m/k).exists() or v!=sha(m/k):diffs[k]=v
    assert all(f.startswith('finish/')or f=='control/load_guard.hpp'for f in diffs)
    assert sha(m/'finish/evaluate.py')==sha(d/'finish/evaluate.py')
    data=dict(baseline=sha(m/'model_provenance.json'),changes=diffs,program=sha(Path(__file__)),source=manifest)
    (d.parent/'build.json').write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
    print('isolated build',len(manifest),len(diffs),flush=True)
if __name__=='__main__':
    assert __debug__;generate(*[Path(a).resolve()for a in sys.argv[1:4]])
