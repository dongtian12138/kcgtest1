"""Entry solver experiment. A cold, independent ungraded process starts
from a recorded GRASP snapshot. Keep every original law and tolerance.
Only the inner solution of a step which failed the normal iteration may
receive the existing force balance correction. No advance, warm pose
or extra authority is added. Do not install this code in a live model.
"""
from 进度 import *
from 指令 import once
from 展开核查 import checkrun,environment
import types,tempfile,traceback
def apply_solver(head,kind,log=False):
    assert kind in ['stock','long','polish','strict','tight_tail']
    if kind!='stock':
        head=once(head,'constexpr int max_iter=640;', 'constexpr int max_iter=4096;')
    if kind in ['polish','strict','tight_tail']:
        key='            mj_fwdConstraint(m,d);\n            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'
        head=once(head,key,'''            mj_fwdConstraint(m,d);
            if(iter>=640){
                // Keep the same constraints, material history and step.
                // Refine the velocity solve before updating pressure.
                static thread_local FreeBearingBalance refine;
                refine.m=m;refine.d=d;refine.first=thrust;
                refine.elastic_start=elastic_start;refine.balance();
            }
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);''')
    if kind=='strict':
        head=once(head,'constexpr double tol=1.e-6;','constexpr double tol=1.e-8;')
        head=once(head,'if(sum<1.e-5)return;', 'if(sum<(iter<640?1.e-5:1.e-7))return;')
    if kind=='tight_tail':
        # Change only the delayed correction. Do not tighten routine
        # end-of-step checks on the approach to the point of failure.
        head=once(head,'    void balance(){','    void balance(double tol=1.e-6){')
        head=once(head,'        constexpr double tol=1.e-6;','')
        head=once(head,'refine.balance();','refine.balance(1.e-8);')
        head=once(head,'if(sum<1.e-5)return;', 'if(sum<(iter<640?1.e-5:1.e-7))return;')
    if log:
        k='            last_iterations=iter+1;last_miss_N=sum;'
        head=once(head,k,k+'''
            if(iter>=64){
                static thread_local FILE* stream=std::fopen(std::getenv("ENTRY_BALANCE"),"wx");
                if(!stream)throw std::runtime_error("diagnostic stream");
                std::fprintf(stream,"%.17g,%d,%.17g,%.17g,%.17g,%d,%d,%d\\n",
                  d->time,last_iterations,last_miss_N,d->qacc[m->nv-1],d->qacc[m->nv-2],
                  d->ncon,thrust,elastic_start);
                if(last_iterations>=635)std::fflush(stream);
            }''')
    return head
def project(v,t,kind):
    return D/v/'试插检验'/t/kind
def prepare(v,t,kind):
    base=cmodel(v);q=project(v,t,kind);src=q/'单元'
    sys.path[:0]=[str(base/'finish'),str(base)]
    from twin import build
    assert build.HOME.resolve()==base
    tag=src/'构建.json'
    for d in ('physics','control'):
        (src/d).mkdir(parents=True,exist_ok=True)
        for f in (base/d).iterdir():
            if f.suffix not in ('.cpp','.hpp'):continue
            out=src/d/f.name
            if f.name=='coupling.hpp':
                code=apply_solver(f.read_text(),kind,True)
                if not out.exists():out.write_text(code)
                assert out.read_text()==code
            else:
                if not out.exists():shutil.copyfile(f,out)
                assert sha(f)==sha(out)
    f=build.compile_unit.__wrapped__
    tool=types.FunctionType(f.__code__,dict(f.__globals__,HOME=src,SRC=src/'physics'))
    lib=tool('entry')
    data=dict(v=v,t=t,kind=kind,original=sha(base/'physics/coupling.hpp'),pressure=sha(src/'physics/coupling.hpp'),
       controller=sha(src/'control/seek.hpp'),library=sha(lib),build=sha(Path(build.__file__)))
    if not tag.exists():write(tag,data)
    assert read(tag)==data and sha(src/'control/seek.hpp')==sha(base/'control/seek.hpp')
    return lib
def run(v,t,kind):
    p,g,o=paths(v,t);root=project(v,t,kind);m=cmodel(v);meter=root/'meter'
    safety(D,305);info=checkrun(v,t);cfg=read(p/'input.json')
    assert not (p/'result.json').is_file() and not (root/'登记.json').exists()
    assert 'ENTRY_S5 pressure iteration did not converge'in p.with_suffix('.log').read_text()
    lib=prepare(v,t,kind)
    assert read(p/'pickup/prefix.json')['status']=='READY'
    assert read(p/'harness.json')['core_count']==32
    assert 'orbit'in cfg['scene']['mode']or cfg['scene']['mode'].startswith('iss_')
    mesh,=(m/'bin').glob('hand-*.bvh')
    meter.mkdir(exist_ok=True);os.chdir(m)
    os.environ.update(environment(meter))
    os.environ.update(F_CORES='32',F_POLICY='L',F_LAYOUT=read(p/'harness.json')['name'],
        F_HAND_MESH=str(mesh),F_HAND_MU=str(read(p/'wire_contact.json')['mu']),
        F_HAND_LOG=str(root/'cable_hand.f64'),F_LOAD=str(root/'digits.f32'),F_ROD=str(root/'harness.f64'),
        F_ORBIT_LEDGER=str(root/'orbit.f64'),ENTRY_BALANCE=str(root/'pressure.csv'))
    from twin import dynamics,sensor,tray,pair,proof
    mode=cfg['scene']['condition']
    features,=[r for r in read(m/'finish/protocol.json')['inputs'].values() if r['tag']==mode]
    assert tray.blocks is pair.blocks is sensor.blocks is proof.blocks
    sensor.blocks[mode]=tuple(features['camera'])
    # Replace an entry library only in this isolated Python process.
    orig=dynamics.compile_unit
    assert not dynamics.entry_function.cache_info().currsize
    dynamics.compile_unit=lambda stage:lib if stage=='entry'else orig(stage)
    from start import begin
    write(root/'登记.json',dict(source=sha(o/'登记.json'),kind=kind,program=sha(lib),build=sha(root/'单元/构建.json'),
       start=sha(p/'pickup/state.npz'),scene=cfg['scene'],recipe=info['config'],input=sha(p/'input.json'),
       pilot=True,scored=False,observer=sha(Path(__file__))))
    # The initial material and wire states are in the saved grasp.
    # The stock harness writer appends to its own independent ledger.
    print('isolated',kind,t,flush=True)
    try:
        report=begin(p/'pickup',root/'start',profile=cfg['settings']['seek'],rule=cfg['scene']['rule'])
        status=report['reason']
    except RuntimeError as e:
        status=str(e);traceback.print_exc()
        if not status.startswith('ENTRY_'):raise
    write(root/'结束.json',dict(state=status,scored=False,registration=sha(root/'登记.json')))
    print(t,kind,status)
if __name__=='__main__':
    assert __debug__
    globals()[sys.argv[1]](*sys.argv[2:])
