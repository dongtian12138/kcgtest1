"""Late-grip timing check on an independent same-state motion. Do not
extend, rescore or overwrite a rejected run. Compare the six physical
and observer channels up to the intervention, then measure each branch.
"""
from 进度 import *
from 试段 import points,control
from 接触扇区 import get
from 封存 import reference_rows
from 受力全窗 import worst
def compare(t,through,mode='retain_room',v='P73',j=193):
    root,d,rec=points(v,t,j,int(through),mode)
    p,g,o=paths(v,t);u=read(rec);file=p/'finish'
    stamp=read(root/'登记.json')
    assert stamp==u['plan']and not u['score'] and not stamp['scored']
    assert sha(root/'登记.json')==u['inputs']==read(d/'receipt.json')['registration']
    assert stamp['inputs']['finish/trajectory.csv.at_'+str(j)]==sha(file/('trajectory.csv.at_'+str(j)))
    assert stamp['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert 'isolated_contact'not in stamp['program']
    start=int(stamp['pre_steps'])
    a,=[z for z in lines(file/'trajectory.csv.forces') if int(z['index'])==j]
    b=lines(d/'trace.csv.forces')[0];assert a['index']==b['index']
    base=[];trial=[];proof={}
    for tag,file0,w,stride in [('2.f64',g/'2.f64',22,1),('thread.f64',file/'m2_steps.f64',18,1),
             ('trace.csv.guard',file/'trajectory.csv.guard',78,32),('trace.csv.sensing',file/'trajectory.csv.sensing',14,32),
             ('trace.csv.poses',file/'trajectory.csv.poses',31,1),('trace.csv.mesh',file/'trajectory.csv.mesh',4,1)]:
        n0=start//stride
        old=reference_rows(v,t,file0,w,n0,(start+int(a['steps']))//stride)
        y=get(v,d/tag,w)
        assert hashlib.sha256(y).hexdigest()==u['streams'][tag]['sha']
        new=y[:(start+int(b['steps']))//stride-n0]
        size=min(len(old),len(new))
        diff=np.flatnonzero((old[:size].view('u8')!=new[:size].view('u8')).any(1))
        same=int(diff[0])if len(diff)else size
        assert same==min(u['streams'][tag]['common'],size)
        proof[tag]=dict(same=same,rows_before=len(old),rows_after=len(new),
             hash_before=hashlib.sha256(old).hexdigest(),hash_after=hashlib.sha256(new).hexdigest())
        if tag in ('2.f64','thread.f64','trace.csv.guard'):base.append(old);trial.append(new)
    def summary(z,a):
        f,h,w=z;assert len(f)==len(h)==int(a['steps'])
        assert str(j)==a['index']
        return dict(steps=len(h),duration_s=len(h)/7680,body_mm=h[-1,16],
          increment_mm=float(a['depth1'])-float(a['depth0']),rotation_deg=math.degrees(float(a['spin1'])-float(a['spin0'])),
          peak=f[:,[19,13,7]].max(0).tolist(),peak100_N=[float(worst(f[:,i],100)[0])for i in [19,13,7]],
          max_pressure_N=h[:,10].max(),pin_min=h[:,13].min(),alerts=int((w[:,71]>0).sum()),flange_N=f[:,[21,15,9]].max())
    old=summary(base,a);new=summary(trial,b)
    doc=dict(score=False,complete=False,v=v,t=t,mode=mode,pilot=sha(rec),full=sha(o/'整程.json'),
      before=old,after=new,signals=proof,program=stamp['program']['program'],source=sha(Path(__file__)))
    write(O/v/('传力短段-'+mode+'-'+t+'.json'),doc)
    for r in (old,new):print(t,round(r['increment_mm'],6),round(r['rotation_deg'],4),np.round(r['peak'],3),np.round(r['peak100_N'],3),r['alerts'])
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
