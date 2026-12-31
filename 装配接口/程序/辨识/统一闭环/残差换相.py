"""One preregistered change to the input residual, using the installed
bounded pilot binary. All episodes are unscored, at existing V10 stations.
No future motion, object truth or changed contact parameter enters control."""
from 支点 import *
from 短段 import metadata,inject,run
from 指令与驱动 import raw
from 受力全窗 import worst
from 同握验算 import digest
import numpy as np,ctypes,io,datetime
sys.path.insert(0,str(W/'管理'))
from 统一结果封存 import unpack
from 末段判读 import receipt
from 回读测功 import observe
def pilot(u,v):
    reg=BASE.parent/v/'统一登记.json';s=read(reg)
    case=s['name'];root=u/'统一闭环';work=root/'实验'/case;model=work/'模型'
    assert s['controller_delta']==read(work/'原提案.json')
    assert all(sha(model/n)==h for n,h in read(work/'build.json')['source'].items())
    official=u/v/'新策略/联试整程/A/模型';fields=read(official.parent/'build.json')['source']
    assert all(sha(model/k)==h for k,h in fields.items()if k!='finish/continuous.cpp')
    assert inject((official/'finish/continuous.cpp').read_text())==(model/'finish/continuous.cpp').read_text()
    sys.path[:0]=[str(model/'finish'),str(model)]
    import drive
    x=drive.residual();a=x.reshape(-1,6)
    assert x.flags['C_CONTIGUOUS']and x.dtype==np.float32 and len(a)%2==0
    b=np.ascontiguousarray(np.roll(a,len(a)//2,axis=0).reshape(x.shape))
    assert digest(x)!=digest(b)and np.array_equal(np.roll(b.reshape(-1,6),len(a)//2,axis=0),a)
    records=[]
    checks=sorted((OUT/'短段核对'/case).glob('A_L??_*.json'))
    selected={a['id']:a['test']for a in s['short_gate']}
    identified={**selected,**{t['key']:t['sha']for t in s['other_slices']}}
    assert set(x.stem for x in checks)==set(identified)
    for check in checks:
        y=read(check);meta=read(OUT/'短段'/case/check.name)['stamp']
        assert sha(check)==identified[check.stem]
        assert y['motion_digest']==s['controller_delta']
        assert meta['source']==sha(root/'来源'/y['tag']/'manifest.json')
        assert not meta['from_tray']
        records.append(dict(name=check.stem,reference=sha(check),station=meta['station'],begin=meta['at'],last=meta['last'],
                            tag=y['tag'],primary=check.stem in selected,lib=y['program']))
    exposure=OUT/'残差换相'/v;spec=exposure/'设计.json'
    pre=dict(version=v,driver=sha(Path(__file__)),reference=sha(reg),samples=len(a),six_col_offset=len(a)//2,inputs=records,
             original=digest(x),alternate=digest(b),binary_loader=sha(HERE.parent/'复握/续到撤手.py'),patch=False,
             purpose='Run all registered pilot windows once more. Circularly shift future 960 Hz 6D residual samples by half of the existing sequence together. Keep every previous packet, state, noise amplitude, controller and physical law. No tray score or prevalence estimate.')
    if not spec.is_file():write(spec,pre)
    assert read(spec)==pre
    return s,model,drive,x,b,exposure,records
def prepare(u,v):
    s,m,_,x,_,_,records=pilot(u,v)
    for t in {q['tag']for q in records}:
        p=u/'统一闭环/来源'/t;f=p/'start/live.mjb'
        digest0=read(p/'manifest.json')['start/live.mjb']
        if not f.exists():
            item=read(u/'V10/冷存'/t/'索引.json')['主试/start/live.mjb']
            assert item['sha']==digest0 and logbelow(u)>10
            w=f.with_suffix('.recovering')
            with w.open('xb')as stream:unpack(item,stream)
            assert sha(w)==digest0
            w.rename(f)
        assert sha(f)==digest0 and all(sha(p/k)==h for k,h in read(p/'manifest.json').items())
    print('locked residual experiment',v,len(records),'reported 6D samples',x.size//6)
def run_one(u,v,key):
    s,model,drive,x,b,out,records=pilot(u,v)
    entry,=[r for r in records if r['name']==key]
    t=entry['tag'];p=u/'统一闭环/来源'/t;at=entry['begin'];end=entry['last']
    directory=u/'统一闭环/残差换相'/v/key;work=directory/'记录'
    assert not directory.exists() and logbelow(u)>10
    assert sha(p/'finish'/f'trajectory.csv.at_{at}')==entry['station']
    history=metadata(p,at)
    assert history==read(OUT/'短段'/s['name']/(key+'.json'))['stamp']['history']
    os.environ['J35_SLICE']=str(16*history['reverse']);os.environ['J35_LAST_SLICE']=str(end)
    write(directory/'开跑.json',dict(spec=sha(out/'设计.json'),key=key,at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    count=[]
    def phase():
        count.append(1)
        return b.copy()
    drive.residual=phase
    os.chdir(model)
    run(model,p,work,at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    a=read(work/'receipt.json')
    assert count==[1] and a['lib']==entry['lib'] and a['source']==sha(p/'manifest.json') and not a['scored']
    write(directory/'已加载.json',dict(signed=sha(work/'receipt.json'),data=digest(b),applied=len(count)))
def baseline(folder,root,key,width):
    f=root/key
    if f.is_file():return raw(f,width)
    index=folder/'统一闭环/短窗冷存/清单.json';item=read(index)[f.relative_to(folder).as_posix()]
    data=io.BytesIO();unpack(item,data)
    return np.frombuffer(data.getbuffer(),'<f8').reshape(-1,width)
def read_one(u,v,key):
    s,model,_,x,b,out,records=pilot(u,v)
    entry,=[r for r in records if r['name']==key]
    root=u/'统一闭环';base=root/'实验'/s['name']/key/'记录'
    d=root/'残差换相'/v/key/'记录';p=d.parent/'已加载.json'
    assert read(p)==dict(signed=sha(d/'receipt.json'),data=digest(b),applied=1)
    z=raw(d/'thread.f64',18);f=raw(d/'2.f64',22);motion=read(d/'run.json')
    assert not motion['warnings']and len(z)==len(f)
    assert np.all(z[:,13]==0)
    a=raw(d/'trace.csv.sensing',14);last=baseline(u,base,'trace.csv.sensing',14)
    n=min(len(a),len(last));bad=np.flatnonzero(np.any(a[:n]!=last[:n],axis=1))
    assert n and len(bad)and bad[0]>0
    images=d/'camera/optics.jsonl';seen=[json.loads(z)for z in images.read_text().splitlines()]if images.is_file()else []
    fields={k:table(d/('trace.csv.'+k))for k in ('qualification','reserve','preload','gap','events','regrasp','forces')}
    proof=observe(d,d/'receipt.json')
    q=receipt(fields,proof);per=q['permitted']
    if per:assert seen and seen[-1]['compatible'] and seen[-1]['read']==per['open']
    holds=fields['forces'][-1];released=holds['index']=='-1'and int(holds['steps'])==23040
    ok=bool(released and per and (z[-23040:,10]>0).all()and(z[-23040:,9]>0).all()
         and not np.any(f[-23040:,[16,10,4,21,15,9]])and not np.any(f[:,[21,15,9]])and not(d/'cable_hand.f64').stat().st_size)
    early=[h for h in proof['data']if h['actual_permit'] and min(h['stop_N'],h['thread_N'])<=0]
    w=f[:,[19,13,7]]
    doc=dict(version=v,source=sha(out/'设计.json'),plan=entry,control=read(d/'receipt.json')['lib'],harness=sha(d/'receipt.json'),
        score=False,primary=entry['primary'],shifted=digest(b),proof=q,evidence=proof,raw=sha(d/'2.f64'),
        first_packet_difference=int(bad[0]),base_signal=digest(last),new_signal=digest(a),steps=len(f),
        three_second_hold=ok,original_decision=motion['decision'],alarm=fields['events'],exposures=len(seen),
        released_before_load=bool(early),peak_N=w.max(0).tolist(),mean100_N=[worst(vv,100)[0] for vv in w.T],
        end_depth_mm=float(z[-1,16]),stop_peak_N=float(z[:,10].max()),end_stop_N=float(z[-1,10]))
    write(out/'复验'/(key+'.json'),doc)
    print(key,'changed',bad[0],'release',per,'hold',ok,'peak',round(w.max(),3),'opening before load',bool(early))
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve()
    {'plan':prepare,'run':run_one,'read':read_one}[sys.argv[3]](u,sys.argv[2],*sys.argv[4:])
