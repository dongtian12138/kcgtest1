"""Play only archived 24 Hz observations, the registered C meshes and
the L laboratory/orbit. Never append poses after a protective stop."""
from 公用 import *
import inspect,types,fcntl
R=HERE.parent/'回放';sys.path.insert(0,str(R))
import 硬件,导帧,出线复核
def scene(v):
    dest=W/'交付件/满针统一'/v
    y=dest/'回放数据';y.mkdir(exist_ok=True,parents=True)
    m=cmodel(v);e=O/v/'帧核对';e.mkdir(exist_ok=True,parents=True)
    data=read(m/'model_provenance.json')
    geo=package(v)/'模型';f=package(v)/data['glb']
    assert data['target']=='C' and data['metal_pairs']==128 and data['glb_sha256']==sha(f)
    model=types.SimpleNamespace(model=geo,S=read(geo/'spec.json')['shell'],variant='C',glb=f,npairs=128)
    model.half=model.S['ring_free_travel']/2
    assert model.half==half(v) and model.S['plug_length']==31.
    library=W/'交付件/校正双环境';old=AD/'验证/L定版'
    common=e/'场景来源.json'
    if not common.exists():
        src=inspect.getsource(硬件.geometry)
        # The exterior follows the CAD assembly. The internal wave and
        # sliding rotor are hidden during normal use. Their deformation
        # is not a simulated relative DOF in the 3D plant.
        src=src.replace('z=Model.from_build(item)','z=reader')
        src=src.replace('J599 · S3 满针','苏州闽航 J599 第4版 · 128 对')
        src=src.replace("'P26_moving','P26_wave',","'P26_moving',")
        if fifth(v):
            assert {p['name']for p in read(geo/'parts.json')if p['group']=='ring'}=={'P26_mark','P26_coupling_ring','P26_rear_collar'}
            src=src.replace('苏州闽航 J599 第4版','苏州闽航 J599 第5版')
            src=src.replace("'P26_moving',","'P26_rear_collar',")
            src=src.replace("item['mount_geometry']['visual_dielectric_mm']","30.31")
            assert "P26_rear_collar" in src
        scope=dict(vars(硬件),reader=model)
        exec(compile(src,'<registered geometry only>','exec'),scope)
        rec=硬件.transfer(L,y)
        rec.update(connectors=[scope['geometry'](m,y)],script=sha(Path(__file__)))
        write(common,rec)
        write(e/'编号/C.json',dict(model_sha=sha(m/'model_provenance.json')))
    assert read(common)['connectors'][0]['file']==sha(y/'接头-C.js')
    for name in ('腕部安装.json','腕部贴合.json'):
        if not (e/name).exists():shutil.copy2(old/name,e/name)
        assert sha(e/name)==sha(old/name)
    if not(y/'腕座.js').exists():shutil.copy2(library/'回放数据/腕座.js',y/'腕座.js')
    assert sha(y/'腕座.js')==sha(library/'回放数据/腕座.js')
    html=(library/'实手回放.html').read_text().replace('三指装配回放 · J599 与 TE','J599 满针装配 · '+v)
    html=html.replace('L 差压复证',v+' · 满针').replace('三指载荷与装配回放','满针装配与三指载荷')
    html=html.replace('class="logo">L','class="logo">C').replace('装配对照.html','满针验证.html')
    js=(library/'回放数据/装配.js').read_text().replace('L 差压复证',v+' · 满针').replace('装配对照.html','满针验证.html')
    (dest/'实手回放.html').write_text(html)
    (y/'装配.js').write_text(js)
    return dest,e
def prepare(v,t):
    if (D/v/'存储'/t/'回放副本.json').exists():
        from 回放副本 import run as restore_view
        restore_view('restore',v,t)
    p,g,o=paths(v,t);m=cmodel(v)
    x=read(o/'实际装载.json');a=read(o/'整程.json')
    raw=D/v/'回放记录'/t
    record=read(raw/'取证.json');assert record['trial_manifest']==x['manifest']==sha(p/'manifest.json')
    stats=read(raw/'载荷限值.json')['全程'];hand=read(raw/'手线.json')
    assert max(abs(i-j)for i,j in zip(stats['峰N'],a['peak']))<.0001
    with (D/v/'画面.lock').open('a')as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        dest,e=scene(v)
        row=dict(name=t,variant='C',code=t[-2:],case=record['case'],lab=record['lab'],level=record['quality'],
            animation_input=sha(raw/'姿态.npz'),retained=sha(raw/'校验清单.json'),forces=stats,elapsed=stats['秒'],
            wire=record['cable'],hand_cable=hand,grade=a['original'],reason=a['reason'],model=sha(m/'model_provenance.json'),
            receipt=record,force_check=dict(stop_min_N=min(a['hold']['stop_normal_sum_N'])) if a.get('hold') else None)
        write(e/'整程'/(t+'.json'),row)
        fw=导帧.pack(L,m,raw,e,dest)
        write(e/'导帧'/(t+'.json'),fw)
        cat=导帧.publish(e,dest)
        path=dest/'回放数据'
        mount=出线复核.layout(path,L,e,True)
        write(e/'出线核对.json',mount)
        out=出线复核.inspect(path,e,raw.parent,t)
        write(e/'显示回读'/(t+'.json'),out)
        print(t,fw['n'],'frames',fw['peak_fidelity_N'],fw['maximum_coordinate_error_mm'],'mm')
if __name__=='__main__':assert __debug__;prepare(*sys.argv[1:3])
