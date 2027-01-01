"""Frozen S5-C adapter. Inherit the published 48-sector thread and
independent smooth inlet. Share no plant, file, or saved state with S4."""
from 公用 import *
from 指令 import once,trial
def baseline():
    from 构建 import bootstrap
    master=published('P51')
    inventory={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (S5/'文件清单.sha256').read_text().splitlines()}
    official=names(master);assert len(official)==146
    assert all(inventory['装配/C/'+k]==n for k,n in official.items())
    for file in ['模型/spec.json','验证/三维/C_7680.json','验证/三维/C_联编.json','验证/限扭/C_150.json']:
        assert inventory[file]==sha(S5/file)
    link=read(S5/'验证/三维/C_联编.json')
    assert all(official[i]==j for i,j in link['input_sha'].items())
    assert [link[i]for i in ('nq','nv','ngeom','nmesh','userdata')]==[30,29,1945,1944,1016]
    s=read(master/'model_provenance.json')
    assert s['model_id']=='J599-S5.0' and s['target']=='C' and s['metal_pairs']==128
    assert s['collar_ownership']=='ring' and s['collar_parts']==28 and s['half_mm']==.525
    shell=read(S5/'模型/spec.json')['shell']
    assert shell['plug_length']==31. and shell['ring_free_travel']==1.05
    assert abs((shell['flange_end']-shell['flange_thickness'])-20.07)<1.e-8
    assert '30.31'in (master/'twin/inhand.py').read_text()and '19.335'in (master/'finish/plant.hpp').read_text()
    assert ref('P51')==1.676 and not read(S5/'验证/限扭/C_150.json')['held']
    # The only non-identical files between the two releases touched by
    # the imported acceleration/observation code are these two headers.
    data=bootstrap()
    assert {k for k in data if k in official and official[k]!=sha(B/k)}=={'finish/surface.hpp','finish/crossing.hpp'}
    legacy=data.pop('finish/整程.py')
    # The veto reader also imported two file helpers from that launcher.
    # Inline the original short definitions, without the fourth-edition setup.
    helpers=legacy[legacy.index('def read(p):'):legacy.index('def setup(')]
    data['finish/视觉止口.py']=once(data['finish/视觉止口.py'],'from 整程 import read,sha','import json,hashlib\n'+helpers)
    def edit(k,f,t):data[k]=once(data[k],f,t)
    n='finish/surface.hpp'
    assert data[n]==once((B/n).read_text(),'#pragma once','#pragma once\n#include "parallel.hpp"')
    data[n]=once((master/n).read_text(),'#pragma once','#pragma once\n#include "parallel.hpp"')
    edit(n,'inline constexpr int nqring=48;','inline constexpr int nqring=48;\nstatic_assert(nqring==j35parallel::bins);')
    n='finish/crossing.hpp'
    reference=(B/n).read_text()
    # Carry only the candidate search and launch site across the versions.
    # S5 retains the remaining projection, clustering, and orphan checks.
    def piece(code):
        j=code.index('head.fill(-1);')+len('head.fill(-1);')
        return code[j:code.index('       if(q.d>1e-8',j)]
    raw=(master/n).read_text()
    assert piece(reference)==piece(raw)
    injected=piece(data[n]).replace('double z[36];for(int j=0;j<36;j++)','double z[3*nqring];for(int j=0;j<3*nqring;j++)')
    assert 'device_check.scan' in injected and 'double z[3*nqring]' in injected
    data[n]=once(raw,piece(raw),injected)
    k='std::vector<Island> islands;'
    edit(n,k,k+'\nj35parallel::Query device_check;\nstd::vector<Pair> retry;std::vector<int> ticket;')
    edit(n,'       const int k=slot(q)%nqring;','       const int k=direction<0?slot(q)%nqring:direction;')
    n='finish/parallel.hpp'
    edit(n,'struct Config {double frame[12];double bands[36];};','constexpr int bins=48;\nstruct Config {double frame[12];double bands[3*bins];};')
    edit(n,'sizeof(Config)==384','sizeof(Config)==1248')
    edit(n,'cfg.bands,bands,36*sizeof(double)','cfg.bands,bands,sizeof(cfg.bands)')
    n='finish/overlap.cu'
    edit(n,'*(12./(2.*3.141592653589793))','*(double(bins)/(2.*3.141592653589793))')
    edit(n,'cell<12 &&','cell<bins &&')
    edit(n,'for(int j=cell;j<36;j+=12)','for(int j=cell;j<3*bins;j+=bins)')
    # S5 camera belt and reference surfaces. The same two optical
    # vetoes remain. Never use the actual nut depth in a decision.
    edit('twin/proof.py','(xyz[:,2]>24.46)','(xyz[:,2]>25.10)')
    for name,key in [('光学接口','config'),('视觉止口','metadata')]:
        edit('finish/'+name+'.py',key+"['guide_and_flange']['z_mm'][1]",'(-20.07)')
    # An independent bound for the possible free 1.05 mm travel.
    n='control/traction.hpp'
    data[n]=once((master/n).read_text(),'14.605-7.85-1.-2.*flex','14.605-7.85-1.05-2.*flex')
    return data
def controller(mode,s):
    from 调度 import shape
    # C5 has its own drive benchmark. The 1.50 Nm run did not reach
    # the shoulder. There is no cap-only claim for 1.676 Nm.
    s=shape(mode,trial('P01','reserve_load',s))
    s=once(s,'fixture_reference=1.424000;','fixture_reference=1.676000;')
    s=s.replace('recent_sum/6.>1.50+3.*','recent_sum/6.>fixture_reference+3.*')
    s=s.replace('last_unload[7]*.001/1.50;','last_unload[7]*.001/fixture_reference;')
    return s
def generate(mode):
    from 持握 import change_pinch
    data=baseline()
    key='finish/continuous.cpp';sup='control/load_guard.hpp'
    data[key]=controller(mode,data[key]);data[sup]=change_pinch(mode,data[sup])
    return data

def build5(v,mode,parent=None,numeric="published"):
    assert fifth(v)and mode.isidentifier()
    assert numeric in ('published','balance_after_limit')
    import inspect
    import 构建
    # Compilation is bounded by a single copy of the published model
    # and six artifacts. The separate run launcher still monitors its own
    # growing high-rate logs. Keep the 300 GiB reserve plus room for both.
    src=published(v)
    source_size=sum(x.stat().st_size for x in src.rglob('*') if x.is_file()and 'bin'not in x.parts)
    safety(D,306+2.*source_size/2**30)
    m=cmodel(v);out=O/v
    if (out/'定版.json').exists():
        from 压力版本 import check as check_numeric
        assert spec(v)['mode']==mode and check_numeric(spec(v))==numeric
        print('already locked',v);return
    assert not (D/v/'整程').exists()
    if parent:
        from 试策固化 import resolve
        assert int(parent[1:])<int(v[1:])
        change,origin=resolve(parent,mode)
    else:
        change=generate(mode);origin=None
    cand=change['finish/continuous.cpp']
    assert not any(w in cand for w in ['trial.id','trial.scene','trial.supply','C_L','J35_SLICE','J35_BOUNDARY_IO','J35_LAST_SLICE'])
    geo=read(O/'五版几何对照.json')
    assert not geo['diff']and geo['native']==geo['accelerated']
    assert all(geo['header'][k]==hashlib.sha256(change['finish/'+k].encode()).hexdigest()for k in geo['header'])
    out.mkdir(parents=True,exist_ok=True)
    pressure=None
    if numeric=='balance_after_limit':
        from 压力版本 import register
        change['physics/coupling.hpp'],pressure=register((src/'physics/coupling.hpp').read_text(),out,
                            O/'P66/记录/C_L19/试插求解对照.json')
    if not m.exists():shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc'))
    if (m/'bin').is_dir()and any((m/'bin').iterdir()):
        assert not (D/v/'整程').exists()and not (out/'定版.json').exists()
        (m/'bin').rename(m.parent/('旧编译-'+str(int(datetime.datetime.now().timestamp()))))
    (m/'bin').mkdir(exist_ok=True)
    for k,s in change.items():(m/k).write_text(s)
    code=once(inspect.getsource(构建.compileall),'c.nuserdata==7','c.nuserdata==1016 and c.ngeom==1945 and c.nmesh==1944 and c.nv==29')
    scope=dict(vars(构建));exec(compile(code,'<compile S5-C>','exec'),scope)
    sp.run([sys.executable,'-B','-c',"import sys;sys.path.insert(0,'finish');from 光学接口 import install;from 视觉止口 import assess;import 后环测高,双侧余隙;from twin import tray,sequence,sensor"],cwd=m,env=clean_env(),check=True)
    cmd=scope['compileall'](m)
    before=names(src);after=names(m)
    assert all(after[k]==h for k,h in before.items()if k not in change)
    assert set(after)==set(before)|set(change)|{'finish/overlap.o'}
    from 压力版本 import verified_text
    h='physics/coupling.hpp'
    if pressure is None:assert before[h]==after[h]
    else:assert (m/h).read_text()==verified_text((src/h).read_text())
    assert all(before[k]==after[k]for k in ['finish/plant.hpp','finish/insert_load.hpp','finish/station.hpp','finish/socket.bin',
        'main.py','inspection.py','finish/evaluate.py','data/grasp.xml','data/surfaces.npz','twin/design.py','twin/dynamics.py','twin/inhand.py',
        'twin/sequence.py','twin/tray.py','physics/mate_tables.hpp','physics/rod.hpp','physics/root_bridge.hpp'])
    assert len(buildids(m))==6
    card=dict(baseline=before['model_provenance.json'],source=after,changes={k:n for k,n in after.items() if n!=before.get(k)})
    write(m.parent/'build.json',card)
    shutil.copyfile(G/'输入/控制.toml',D/v/'控制.toml')
    patch=[]
    # Only derivative controller deltas are published, no manufacturer CAD.
    for k in ('finish/continuous.cpp','control/load_guard.hpp','control/traction.hpp'):
        patch+=difflib.unified_diff((G14/k).read_text().splitlines(True),change[k].splitlines(True),fromfile='G14/'+k,tofile=v+'/'+k)
    (out/'控制差异.patch').write_text(''.join(patch));(out/'.gitattributes').write_text('*.patch -text -whitespace\n')
    write(out/'定版.json',dict(version=v,mode=mode,stamp=now(),model='S5-C',pairs=128,baseline=card['baseline'],original=before,compiler=cmd,
        assembly=after,root=canonical(after),build=sha(m.parent/'build.json'),compiled=buildids(m),physical_history=1016,angular_bins=48,
        controls_vs_S5=sorted(card['changes']),settings=sha(D/v/'控制.toml'),controller_changes=sha(out/'控制差异.patch'),
        ground_control=sha(V/'统一登记.json'),reference=ref(v),bench=sha(benchmark(v)),script=sha(Path(__file__)),
        sector_evidence=sha(O/'五版几何对照.json'),release=sha(S5/'文件清单.sha256'),manifest=sha(src/'运行清单.json'),
        unmodified_physics=pressure is None,pressure_solver=pressure,brake_scale=ref(v),promoted=origin))
    print('locked',v,mode,spec(v)['root'])

if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==2:print('files',len(generate(sys.argv[1])))
    else:build5(*sys.argv[1:])
