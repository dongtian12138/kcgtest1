"""Compare one common pressure intervention at every in-turn alarm.
The incoming state can be from a current slice or a registered main
trajectory. Use the identical exogenous residual sequence and verify
the first divergent servo command before interpreting the result."""
from 支点 import *
from 受力全窗 import raw,worst,COLS
from 续到撤手 import run
from 末段判读 import receipt
from 保护回读 import sample
from 正转短段 import measure
from 同握验算 import digest
from 协同限速 import policy
import ctypes,numpy as np,datetime
def root(u):return u/'统一闭环'
def signals(u,group,key):
    if group=='offset':
        return root(u)/'残差换相/G12'/key/'记录'
    if group=='long':
        return root(u)/'同握反证/G11/coherent'/key/'记录'
    raise ValueError(group)
def events(u,group,key):
    area=signals(u,group,key)
    sections=table(area/'trace.csv.forces')
    se={int(z['index']):z for z in sections}
    return [int(a['index'])for a in table(area/'trace.csv.events')
               if int(a['event'])>0 and int(a['index'])in se and se[int(a['index'])]['act']=='6']
def prepare(u,group,key,j,method='shared_rate'):
    z=signals(u,group,key)
    assert j in events(u,group,key)
    t=key[:5];begin=int(key.split('_')[2])
    p=(root(u)/'来源'/t if group=='offset' else root(u)/'同握反证/G11/来源'/str(begin)/t)
    assert sha(p/'manifest.json')==read(z/'receipt.json')['source'] if (z/'receipt.json').exists()else (
        read(OUT/'同握反证/G11/coherent'/(key+'_登记.json'))['source']==sha(p/'manifest.json'))
    previous=root(u)/'实验/coherent/模型';revised=root(u)/'实验'/method/'模型'
    assert read(previous.parent/'原提案.json')==read(BASE.parent/'G12/统一登记.json')['controller_delta']
    assert read(revised.parent/'原提案.json')=={k:hashlib.sha256(b.encode()).hexdigest()for k,b in policy(u,method).items()}
    logs=table(z/'trace.csv.forces');g=table(z/'trace.csv.policy')
    k0=sum(int(a['steps'])for a in logs if 0<=int(a['index'])<j)
    k1=sum(int(a['steps'])for a in logs if 0<=int(a['index'])<=j)
    first=raw(z/'trace.csv.guard',78)
    s=read(p/'manifest.json');rev=sum(float(a['command_deg'])<0 for a in g if a['record']=='turn'and int(a['index'])<j)
    if group=='long':rev+=read(OUT/'同握反证/G11/coherent'/(key+'_登记.json'))['selection']['rev']
    target=root(u)/'加力对照'/method/(group+'_'+key+'_'+str(j))
    src=target/t
    static=['start/live.mjb','start/arm.mjb','start/carry.npz','input.json','harness.json','wire_contact.json',
         'finish/request.json','pickup/prefix.json','pickup/depth.npz']
    meta={}
    for k in static+[f'finish/trajectory.csv.at_{j}']:
        remote=(p/k)if k in static else z/f'trace.csv.at_{j}'
        if k in static:assert sha(remote)==s[k]
        dest=src/k;dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():dest.symlink_to(remote)
        meta[k]=sha(remote)
    if not(src/'manifest.json').exists():write(src/'manifest.json',meta)
    assert read(src/'manifest.json')==meta
    entry=dict(t=t,case=key,source=group,method=method,previous_build=sha(previous.parent/'build.json'),
           candidate=sha(revised.parent/'build.json'),initial=sha(src/'manifest.json'),at=j,start=k0,stop=k1,
           first_packet=int(first[0,0]),reverse=rev,reproducible=True,as_complete=False)
    save=OUT/'加力对照'/method/(target.name+'_登记.json')
    if not save.is_file():write(save,entry)
    assert read(save)==entry
    return entry,src,target,revised,save

def launch(u,group,key,j,method):
    entry,src,target,m,save=prepare(u,group,key,j,method)
    d=target/'记录';assert not d.exists() and logbelow(u)>10
    os.environ.update(J35_SLICE=str(entry['reverse']*16),J35_LAST_SLICE=str(j+5))
    sys.path[:0]=[str(m/'finish'),str(m)]
    import drive
    alt=group=='offset'
    signal=drive.residual()
    if alt:
        a=signal.reshape(-1,6);b=np.ascontiguousarray(np.roll(a,len(a)//2,axis=0).reshape(signal.shape))
        ref=read(OUT/'残差换相/G12/设计.json')
        assert digest(b)==ref['alternate']
        drive.residual=lambda:b.copy()
    write(target/'输入.json',dict(advanced=alt,key=sha(save),signal=digest(drive.residual()),
               program=sha(Path(__file__)),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    os.chdir(m);run(m,src,d,j);assert not ctypes.CDLL(None).fflush(None)
def readout(u,group,key,j,method):
    entry,src,target,m,save=prepare(u,group,key,j,method)
    new=target/'记录';old=signals(u,group,key)
    assert read(new/'receipt.json')['source']==entry['initial'] and not read(new/'run.json')['warnings']
    start=entry['start'];y=raw(old/'2.f64',22);x=raw(new/'2.f64',22)
    q=raw(old/'trace.csv.guard',78);z=raw(new/'trace.csv.guard',78)
    idx=int(np.searchsorted(q[:,0],z[0,0]));ref=q[idx:idx+len(z)]
    n=min(len(z),len(ref));k=np.flatnonzero(np.any(z[:n,64:67]!=ref[:n,64:67],axis=1))
    if not len(k):raise RuntimeError('no control change')
    a=int(k[0]);assert digest(z[:a])==digest(ref[:a])
    assert np.array_equal(z[a,:43],ref[a,:43]) and np.all(z[a,64:67]<=ref[a,64:67])
    assert np.any(z[a,64:67]<ref[a,64:67])
    # The phase starts after the previous physical step. Only compare
    # indices whose pre-command equality has also been observed directly.
    nprefix=min(len(x),len(y)-start)
    assert abs(x[0,0]-y[start,0])<1.e-7
    diff=np.flatnonzero(np.any(x[:nprefix]!=y[start:start+nprefix],axis=1))
    identical=int(diff[0])if len(diff)else nprefix
    assert identical>=a*32-1 and identical>0,(a,identical)
    def metrics(data):
        rows=[a for a in table(data/'trace.csv.forces')if j<=int(a['index'])<=j+5]
        first=sum(int(a['steps'])for a in table(data/'trace.csv.forces')if 0<=int(a['index'])<j)
        end=first+sum(int(a['steps'])for a in rows)
        w=raw(data/'2.f64',22)[first:end,COLS]
        pressure=raw(data/'thread.f64',18)[first:end]
        guard=[a for a in table(data/'trace.csv.events')if j<=int(a['index'])<=j+5 and int(a['event'])>0]
        return dict(first=first,steps=len(w),peak_N=w.max(0).tolist(),
                   peak100_N=[worst(vv,100)[0]for vv in w.T],over30_s=float((w.max(1)>30.).sum())/7680.,
                   events=guard,last_stop_N=float(pressure[-1,10]),depth_mm=float(pressure[-1,16]),
                   rotation_deg=float((float(rows[-1]['spin1'])-float(rows[0]['spin0']))*180./np.pi),
                   peak_hand_drive_Nm=max(float(a['max_drive_Nm'])for a in rows),force=digest(w.copy()))
    baseline=metrics(old);counter=metrics(new)
    assert baseline['events']
    data={k:table(new/('trace.csv.'+k))for k in ('regrasp','qualification','preload','reserve','events','gap')}
    proof=receipt(data,measure(new,new/'receipt.json'))
    decision=read(new/'run.json')['decision']
    info=dict(selection=sha(save),source=sha(Path(__file__)),model=sha(m/'finish/continuous.cpp'),
              changed_at_step=int(z[a,0]),pressure_prefix=identical,same_input_packets=a+1,sample_time=float(z[a,3]),
              delta_mrad=((z[a,64:67]-ref[a,64:67])[::-1]*1.e3).tolist(),baseline=baseline,candidate=counter,
              proof=proof,decision=decision,as_whole=False)
    write(save.parent/(target.name+'.json'),info)
    print(target.name,identical,a,[(round(max(h['peak_N']),2),round(max(h['peak100_N']),2),round(h['last_stop_N'],1),len(h['events']))for h in [baseline,counter]],proof['permitted'])
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();op,group,key=sys.argv[2:5];j=int(sys.argv[5]);name=sys.argv[6]
    {'run':launch,'read':readout}[op](u,group,key,j,name)
