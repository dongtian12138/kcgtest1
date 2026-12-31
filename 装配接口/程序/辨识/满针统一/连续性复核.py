"""Post-hoc consistency checks of independent S5 experiments. No simulator
receives these hashes or traces. All metrics and grades use one fresh
trajectory. A prefix mismatch is a finding and never a reason to replace it."""
from 进度 import *
def streams(p,main=False):
    q=p/'finish'if main else p
    meter=p.with_name(p.name+'-meter')if main else p
    name='trajectory.csv'if main else 'trace.csv'
    z=q/(name+'.forces')
    return [(x,y,b)for x,y,b in [
        (meter/'2.f64',22,1),(q/('m2_steps.f64'if main else'thread.f64'),18,1),
        (q/(name+'.guard'),78,32),(q/(name+'.sensing'),14,32),(q/(name+'.poses'),31,1),
        (q/(name+'.mesh'),4,1)]],lines(z)
def machine(start,rows,i):
    total=start
    for a in rows:
        k=int(a['index'])
        if k==i:return total
        if k>=0:total+=int(a['steps'])
    if i is None:return total
    raise RuntimeError(f'missing completed operation {i}')
def digest(f,width,lo,hi):
    assert hi>lo and 0<=lo and f.stat().st_size>=8*width*hi,(f,width,lo,hi)
    n=(hi-lo)*width*8;h=hashlib.sha256()
    with f.open('rb')as fi:
        fi.seek(lo*width*8)
        while n:
            chunk=fi.read(min(4<<20,n));assert chunk
            n-=len(chunk);h.update(chunk)
    return h.hexdigest()
def phase(p,origin,first,after,main=False):
    files,rows=streams(p,main)
    lo,hi=[machine(origin,rows,k)for k in (first,after)]
    aim=[]
    for f,w,s in files:
        a=lo//s-origin//s;b=hi//s-origin//s
        aim.append(dict(width=w,stride=s,rows=b-a,hash=digest(f,w,a,b)))
    return dict(first_op=first,first_step=lo,after=after,last_step=hi,channels=aim)
def signature():
    # First compute immutable interval digests for the old contexts.
    v='P52';t='C_L01'
    p,g,o=paths(v,t)
    b=D/v/'试段/proof_fixed/C_L01_178_198/记录'
    c=D/v/'同抓/swivel/shared_duty/C_L01_193_198/记录'
    d=D/v/'卸载段/swivel/shared_duty/pulse_speed/C_L01_194_198/记录'
    assert not read(o/'整程.json')['outcome']and read(o/'整程.json')['record']==sha(p/'result.json')
    for x in [b,c,d]:
        assert read(x/'run.json')['warnings']==[]and not read(x.parent/'登记.json')['scored']
    assert read(O/'P54/末段卸载复核.json')['scored']==False
    early={k:sha(p/k)for k in ['start/entry.csv','start/poses.npy','start/carry.npz','harness.json','wire_contact.json']}
    early.update({'meter/'+k:sha(g/k)for k in ['0.f64','1.f64']})
    r1=phase(p,0,0,178,True)
    r2=phase(b,r1['last_step'],178,194)
    i=machine(r1['last_step'],streams(b)[1],193)
    r3=phase(c,i,193,194)
    r4=phase(d,r3['last_step'],194,None)
    assert i==int(raw(c/'trace.csv.guard',78)[0,0])-32
    x=phase(b,r1['last_step'],193,194)
    state='trace.csv.rest_194'
    assert sha(b/state)==sha(c/state)
    # The diagnostic trailer stored the full C++ Evidence object. The
    # offset after the seven bools is padding before the next double;
    # 交接时序.py asserts the compiler ABI for this exact pilot.
    left=(b/(state+'.ctrl')).read_bytes();right=(c/(state+'.ctrl')).read_bytes()
    assert len(left)==len(right)==3181
    gap=[k for k,(l,r)in enumerate(zip(left,right))if l!=r]
    padding=8+4+8+2*608+608+1+4+7
    assert padding==1856 and set(gap).issubset({padding})
    fixed=D/v/'卸载段/swivel/shared_duty/proof_fixed/C_L01_194_198/记录'
    same=phase(b,r1['last_step'],194,None)==phase(fixed,r2['last_step'],194,None)
    assert same
    out=dict(reference_only=True,early=early,segments=[r1,r2,r3,r4],
        duplicate_station=sha(b/state),ctrl_nonmatching_bytes=gap,unused_alignment_padding=padding,
        identical_hold_to_open_fixed_pressure=same,
        contexts=['P52 full ground until the held grip','proof_fixed diagnostic to the start of the hold',
                  'shared_duty same-grasp diagnostic','pulse_speed from the loaded hold'],
        nested_identical=x==r3,channels=['finger forces','thread','supervisor','wrist sensing','poses','overlap'],
        records=[sha(p/'manifest.json'),*[sha(z.parent/'登记.json')for z in [b,c,d]]],
        code=sha(Path(__file__)),resumed_count=3,metric_source=False)
    write(O/'P54/独立对照摘要.json',out)
    print('reference',x==r3,[(r['first_step'],r['last_step'])for r in [r1,r2,r3,r4]])
def fresh():
    v='P54';t='C_L01'
    p,g,o=paths(v,t);ref=O/v/'独立对照摘要.json';targets=read(ref)
    assert read(o/'登记.json')['from_tray']and read(o/'实际装载.json')['fresh']
    assert not read(p/'input.json')['reuse']and 'resume_index'not in read(p/'finish/request.json')
    first={k:sha(g/k[6:]if k.startswith('meter/')else p/k)==h for k,h in targets['early'].items()}
    differences=[]
    for title,q in zip(targets['contexts'],targets['segments']):
        try:
            r=phase(p,0,q['first_op'],q['after'],True)
            matching=[i==j for i,j in zip(q['channels'],r['channels'])]
            differences.append(dict(context=title,identical=r==q,by_channel=matching,observation=r))
        except RuntimeError as why:
            differences.append(dict(context=title,identical=False,note=str(why)))
    doc=dict(observation_only=True,trial=t,version=v,enrolled=sha(o/'登记.json'),
             measurement=sha(p/'manifest.json'),reference=sha(ref),early=first,
             comparison=differences,all_equal=all(first.values()) and all(x['identical']for x in differences),
             code=sha(Path(__file__)))
    write(o/'不同起点交叉复核.json',doc)
    print('fresh',doc['all_equal'],[(x['context'],x['identical'])for x in differences])
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('signature','fresh')
    globals()[sys.argv[1]]()
