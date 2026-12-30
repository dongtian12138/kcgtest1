"""Unmodified-camera replay, from initial depth images and original joint
encoder times. The physical motion lines are independent post-hoc evidence."""
import sys,os,hashlib,json,csv,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
from 端面投影 import amend
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def read_inputs(t):
    from twin.proof import encode,fk,o
    from twin.registration import register
    d=t/'pickup';s=read(d/'prefix.json');y=s['observations']
    captures={k['name']:k['time_s']for k in s['frames']if k['name']in ('proof0','proof1')}
    assert len(captures)==2
    pairs=[]
    with np.load(d/'coordinates.npz',allow_pickle=False)as states:
        z=np.vstack([states['stage_'+str(j)][:,:22]for j in range(len(states.files))])
    with np.load(d/'depth.npz',allow_pickle=False)as shots:
        for j in ['proof0','proof1']:
            step=int(round(s['hz']*captures[j]));assert abs(z[step,0]-captures[j])<1.e-7
            angles=encode(z[step,1:22]);assert len(angles)==15
            pairs.append([shots[j+'_'+col]for col in ('z','rays','matrix')]+[angles])
    frames,off=register(pairs,fk,lambda tile,calib,arm:o.mask(tile,calib,o.hand_links(arm)))
    assert (off is None and y.get('proof_common_mm')is None)or np.allclose(y['proof_common_mm'],off,rtol=0,atol=1e-8)
    return frames,y
def examine(m,t,out,group):
    sys.path[:0]=[str(m),str(m/'finish')]
    from twin import proof
    from twin.inhand import estimate
    assert sha(m/'twin/proof.py')==sha(Path(proof.__file__))
    # Isolate the proposed measurement, keeping the inherited judge and
    # retention implementation byte-for-byte unchanged.
    code=amend((m/'twin/proof.py').read_text());active=dict(vars(proof))
    exec(compile(code,'<projection>','exec'),active)
    frames,y=read_inputs(t);axes=estimate(frames)[2];rows=[]
    for j,k in enumerate(axes):
        assert k and np.allclose(k['normal'],y['measured_axis'][j]['normal'],atol=1.e-9,rtol=0)
        assert np.allclose(k['point'],y['measured_axis'][j]['point'],atol=1.e-9,rtol=0)
    xyz=[proof.read(*u)for u in frames]
    old=[proof.shell(p,True,local_check=False)for p in xyz]
    def test(p,k):return active['shell'](p,True,local_check=False,axis=k)
    new=[test(p,k)for p,k in zip(xyz,axes)]
    for i,(a,b) in enumerate(zip(old,new)):
        assert a['back']==b['back']and a['z']==b['z']and a['mad']==b['hand_mad']
        rows.append(dict(before=a,after=b,normal=axes[i]['normal'],tilt_deg=math.degrees(math.acos(axes[i]['normal'][2]))))
    def decide(s,est):
        return proof.retained(*s,y['proof_hand'],est,np.array([y['proof_min']]),y['proof_dq'])
    previous=decide(old,axes);policy=decide(new,axes)
    assert previous['reason']==y['proof_optical']
    negative=[]
    def negate(key,row,est):
        z=decide([new[0],row],est);negative.append(dict(kind=key,status=row['status'],outcome=z['reason']))
        if z['reason']=='CONSISTENT':raise ValueError((key,row))
    p=xyz[1];axis=axes[1]
    negate('removed_object',test(p[:0],axis),axes)
    negate('missing_back',test(p[p[:,2]<=27.],axis),axes)
    negate('sensor_error',test(np.full_like(p,np.nan),axis),axes)
    negate('no_collar',test(p[np.linalg.norm(p[:,:2],axis=1)<20.9],axis),axes)
    negate('nonunit_normal',test(p,dict(axis,normal=[0.,0.,0.])),axes)
    negate('inverted_normal',test(p,dict(axis,normal=[0.,0.,-1.])),axes)
    for label,v in [('left_on_tray',[0.,0.,-float(y['proof_hand'])]),('axial_slip',[0.,0.,-2.5]),('lateral_slip',[1.,0.,0.])]:
        step=np.array(v)
        # Change the second observation in hand coordinates. Refit the
        # independent axial estimate, do not supply the translated pose.
        from twin.inhand import face
        warped=p+step;est=face(warped)
        negate(label,test(warped,est),[axes[0],est])
    # Nonplanar distortion of the outer ring only; leave inner face visible.
    q=p.copy();center=np.array(axes[1]['point']);d=np.linalg.norm(q[:,:2]-center[:2]-q[:,2,None]*np.array(axis['normal'][:2]),axis=1)
    mask=(d>15.)&(d<18.)&(q[:,2]>27.)
    q[mask,2]+=np.where(np.arange(mask.sum())%2==0,.8,-.8)
    from twin.inhand import face
    est=face(q)
    negate('split_surface',test(q,est),[axes[0],est])
    # Read simulation history for diagnosis only after decisions are complete.
    with (t/'pickup/history.csv').open()as f:hist={r['stage']:r for r in csv.DictReader(f)}
    p0,p1=hist['grip'],hist['weigh']
    s=dict(tag=t.name,group=group,material='registered depth tiles',code=sha(Path(__file__)),generator=sha(here/'端面投影.py'),
          reference_proof=sha(m/'twin/proof.py'),updated_proof=hashlib.sha256(code.encode()).hexdigest(),unchanged_retention=True,
          source={k:sha(t/'pickup'/k)for k in ['prefix.json','depth.npz','coordinates.npz','history.csv']},
          before=previous,proposed=policy,original_encoder=y['proof_encoder'],encoder_lift_mm=y['proof_hand'],
          photos=rows,negative=negative,scored=False,truth=dict(grip_tilt=float(p0['tilt']),weigh_tilt=float(p1['tilt']),
               lifted_mm=float(p1['world_z'])-float(p0['world_z']),in_hand_delta_z_mm=float(p1['z'])-float(p0['z'])))
    out.mkdir(exist_ok=True,parents=True)
    (out/(group+'_'+t.name+'.json')).write_text(json.dumps(s,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    print(group,t.name,previous['reason'],policy['reason'],[(round(x['before']['mad'],4),round(x['after']['mad'],4))for x in rows],
          'lift',round(s['truth']['lifted_mm'],4),len(negative))
if __name__=='__main__':
    assert __debug__;examine(*[Path(x).resolve()for x in sys.argv[1:4]],sys.argv[4])
