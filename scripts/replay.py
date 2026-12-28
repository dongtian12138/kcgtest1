"""Build a portable, offline trajectory viewer. Run in the simulation venv.
Inputs are recorded samples only. Both gripper linkages follow simulated joint states.
"""
from pathlib import Path
import os,json,hashlib,base64,gzip,re,argparse,sys,subprocess
root=Path(__file__).resolve().parents[1]
base=(root/'assembly/replay').resolve()
cli=argparse.ArgumentParser(description="由完整仿真档案生成三维回放。只读取已核对的记录。")
cli.add_argument("run",type=Path)
cli.add_argument("destination",type=Path)
args=cli.parse_args()
V=args.run.resolve()
case_id=V.name
verified=json.loads((root/'results/选例'/case_id/'sampling.json').read_text())
X=root/'assembly'
destination=args.destination.resolve()
if destination.is_relative_to(V) or destination.exists() or destination.suffix.lower()!=".html":
    cli.error("请在原记录目录之外指定尚不存在的 .html 文件")
sys.path[0:0]=[str(X),str(X/'finish')]
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
subprocess.run([sys.executable,'-B',str(X/'main.py'),'--verify',str(V)],check=True)
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from twin.clearance import transforms,layout,flip
from twin.data import roster
def read(k):return json.loads((V/k).read_text())
r=read('result.json')
if 'hold' not in r or not r['checks']['opened_and_withdrawn']:
    cli.error("只导出有完整撤手和末窗记录的运行。中止原因请看 summary.md")
cfg=read('pickup/parameters.json')
h=read('input.json')
seek=h['settings']['seek']
timeline=np.load(V/'path.npz')
# Include each phase boundary and make a list of actual states at <= 40 ms intervals.
allq=timeline['poses']
ids=np.unique(np.r_[0,np.searchsorted(allq[:,0],np.arange(0,allq[-1,0],.025)),
                 np.flatnonzero(timeline['blocks'][1:]!=timeline['blocks'][:-1])+1,len(allq)-1])
q=allq[ids]
T=transforms(q)
core=T[:,-1]@flip
nut=core.copy()
nut[:,:3,:3]=core[:,:3,:3]@Rotation.from_rotvec(np.c_[np.zeros((len(q),2)),q[:,24]]).as_matrix()
nut[:,:3,3]+=core[:,:3,2]*q[:,23:24]
socket=np.array(cfg['socket'])
Ts=np.concatenate([T[:,:-1],core[:,None],nut[:,None]],axis=1)
def compact(a):
    return np.concatenate((a[...,:3,3],Rotation.from_matrix(a[...,:3,:3].reshape(-1,3,3)).as_quat().reshape(*a.shape[:-2],4)),axis=-1)
motion=np.c_[q[:,0],compact(Ts).reshape(len(q),-1)]
# The dynamics model uses the physical slide and hinge, in that order.
from twin.clearance import rig_data
import mujoco as mj
mg=rig_data();dg=mj.MjData(mg)
for i in range(0,len(q),31):
    dg.qpos[:]=q[i,1:]
    mj.mj_kinematics(mg,dg)
    assert np.allclose(nut[i,:3,3],dg.body('ring').xpos,atol=1e-8,rtol=0)
    assert np.allclose(nut[i,:3,:3],dg.body('ring').xmat.reshape(3,3),atol=1e-8,rtol=0)
cable,_=layout(-31.0134,30.,80.,[cfg['lead_deg']],2.5,80.+250.-30.-80*np.pi/2.)
def f(frame):
    return (np.linalg.inv(socket)@frame)[:,2,3]
t0=r['pickup_s'];t1=r['milestone_s']
pre=np.load(V/'pickup/coordinates.npz')
a=np.concatenate([pre[k][:,[0,23,24,25]]for k in pre.files])
p=np.load(V/'start/tap.npz')
e=pd.DataFrame(p['values'],columns=p['columns'])
eng=pd.read_csv(V/'start/entry.csv')
z=pd.read_csv(V/'finish/trajectory.csv')
end=pd.read_csv(V/'finish/trajectory.csv.forces')
# A separate 240 Hz front packet stream preserves the drop event.
front=np.c_[t0+e.step/1920.,e.stage,e.filtered_z,e.mean_z,-e.encoder_z,np.rad2deg(e.pose_c),
          -e.pose_z,e.filtered_c/1000.,e.packet_z,e[['key'+str(i)for i in range(5)]].sum(axis=1),e.bins,
          e.filtered_c,np.degrees(e.speed),np.degrees(e.slip_c)]
t=z.t.values
j=z[['n1','n2','n3']].sum(axis=1).values
print(z[['n1','n2','n3','ring_normal','body_normal','finger1']].iloc[0],j.max())
back=np.c_[t,z['index'],z.act,z.filter_z,z.filter_angle/1000.,-z.item_z,-z.nut_z,np.rad2deg(z.spin-z.spin.iloc[0]),
          z.thread_normal,z.stop_normal,z.clip_positions,z.body_normal+z.ring_normal,z.play]
# Also store per-digit forces for the pick and front carrier.
forces=np.r_[a[::32],np.c_[eng.time+t0,eng.f1,eng.f2,eng.f3]]
phases=end[end['index']>=0][['index','act','t0','t1']].to_numpy()
assert np.min(np.diff(front[:,0]))>0 and np.diff(back[:,0]).min()>=-1e-8
# Telemetry and kinematic samples are independent logs. Verify the physical convention at rotation.
late=q[:,0]>=t1
d=np.interp(q[late,0],t,-z.item_z)
print('depth drift',np.max(abs(d+f(core)[late])),np.max(abs(np.interp(q[late,0],t,-z.nut_z)+f(nut)[late])))
assert np.max(abs(d+f(core)[late]))<.2
data=bytearray()
def binary(arr,dtype='<f4'):
    arr=np.ascontiguousarray(arr,dtype=dtype)
    k=len(data);raw=arr.tobytes();data.extend(raw)
    data.extend(bytes((-len(data))%4))
    return [k,*arr.shape]
# The logged force at the beginning of a step takes precedence over the sparse plot.
hz=read('finish/request.json')['sub']*1920
assert hz==7680 and r['hold']['steps']==23040
rawsteps=np.memmap(V/'finish/m2_steps.f64',mode='r',dtype='<f8').reshape(-1,18)
assert len(rawsteps)==r['mesh_ledger']['steps']
positive=np.flatnonzero(rawsteps[:,10]>0)
seat_s=None if not len(positive) else t1+int(positive[0])/hz
assert (seat_s is not None)==r['checks']['seat_reaction_seen']
check=read('result.json')['checks']
th=r['hold']['thread_normal_sum_N'];stp=r['hold']['stop_normal_sum_N']
if r['outcome']=='SEATED_AND_LOADED':
    label='撤手后持续承载'
elif seat_s is None:
    label='已撤手，未检测到止口反力'
elif stp[1]==0 and th[1]==0:
    label='已撤手，止口及牙面失载'
elif stp[0]==0:
    label='已撤手，止口曾失载'
else:
    label='撤手后复核未通过'
story=label+'。末 3 秒止口最低 %.2f N，牙面最低 %.2f N。'%(stp[0],th[0])
meta=dict(socket=compact(socket).tolist(),table=cfg['table'],q=binary(motion),pre=binary(forces),front=binary(front),back=binary(back),
    cable=cable[0].round(4).tolist(),phases=phases.tolist(),end=r['simulated_s'],t0=t0,t1=t1,fall=t0+r['seek_clock_s']['fall'],
    scan=t0+r['seek_clock_s']['scan'],bins=t0+r['seek_clock_s']['three_bins'],thread=(r['first_sample_thread'] or dict(s=float(phases[3,2])+r['release_trace']['first_thread_s_from_open']))['s'],
    seat=seat_s, outcome=r['outcome'],story=story, caption=label, hz=hz,
    late=r['seek_clock_s']['beyond_shoulder']+t0,accepted=r['outcome']=='SEATED_AND_LOADED',names=list(roster)+['core','nut','band','socket'],
    shapes={},source=hashlib.sha256((V/'finish/trajectory.csv').read_bytes()).hexdigest())
# No time markers depend on a particular scene number. The 3-D part and
# the keys are determined from independent pose and measurement records.
history=r['contact_history']
def times(name):
    return [q['absolute_s'] for q in history['events'] if q['name']==name]
def first(seq,default):
    return seq[0] if seq else default
stop=times('verify')[-1] if times('verify') else t0+max(0.,r['seek_clock_s']['confirm_turn_end'])
scan=first(times('seek'),stop)
release=first(times('unstick'),-1.)
brake=max((x for x in times('verify') if x<release),default=release)
restart=first([x for x in times('seek') if x>release],stop)
decoy=first([t0+v for v in history['first_fall_in_each_search_s'] if v>=0 and t0+v<stop-.65],-1.)
lo=t0+e.step/1920.
edge=e[(lo>=stop-.40)&(lo<=stop)&(e.bins>=1)]
single=stop if edge.empty else t0+float(edge.step.iloc[0])/1920.
shelf=max(stop,meta['bins'])
pick=pd.read_csv(V/'pickup/history.csv').set_index('stage').end_s
reversed_turns=end.loc[end.act==6,['index','spin0','spin1']]
reverse=[int(a['index']) for _,a in reversed_turns.iterrows() if a.spin1-a.spin0<-.05]
meta.update(scan=scan,has_scan=bool(times('seek')),restart=restart,candidate=decoy,brake=brake,
    release=release,fall=single,stop=stop,bins=shelf,calm=phases[1,3],axial=seek['seek_n'],
    span_ms=round(1000*seek['average_ticks']/240),reverse=reverse,
    hand=float(pick.tare),proof=float(pick.grip),move=float(pick.picture_proof),
    stopmin=r['hold']['stop_normal_sum_N'][0],angle=r['net_nut_deg'],steps=r['steps'],
    transfer=r['handoff_mm'],turns=r['n_turns'],clicks=first(times('center'),t0+1.),
    relief=float(end[(end.act==5)&(end.t0>=float(end[end.act==6].t1.max())-1.e-6)].t0.iloc[-1]))
assert np.all(np.isfinite(front)) and scan<=shelf<=t1<meta['relief']
raw=np.load(base/'real.npz')
for name in meta['names']:
    # Merge repeated positions before quantization. Preserve every triangle in the connector.
    if name in ('core','socket','nut','band'):
        v,t=raw[name+'v'],raw[name+'f']
        v,ix=np.unique(v,axis=0,return_inverse=True)
        t=ix.ravel()[t]
    else:
        y=np.load(base/'meshes'/(name+'.npz'))
        v,t=y['v'],y['t']
    lo=v.min(axis=0)
    sc=np.ptp(v,axis=0)/65535
    u=np.rint((v-lo)/sc).astype('<u2')
    assert (abs(u*sc+lo-v)<.01).all()
    # Keep the original surface indices even at clipping planes.
    meta['shapes'][name]=dict(lo=lo.tolist(),scale=sc.tolist(),v=binary(u,'<u2'),f=binary(t,'<u2' if len(v)<65536 else '<u4'))
    print(name,len(v),len(t)) if name in ('core','socket','nut') else None
import ast
keytext=(X/'physics/geometry_data.hpp').read_text().split('keys[] = ')[1].split(';')[0]
keys=ast.literal_eval(keytext.replace('{','[').replace('}',']'))
meta['keys']=[]
from scipy.spatial import ConvexHull
for _,_,v,p,edge in keys:
    v=np.array(v)
    xy=v[v[:,2]<1,:2]
    xy=xy[ConvexHull(xy).vertices]
    b=xy.mean(0)
    meta['keys'].append(dict(xy=xy.tolist(),az=float(np.arctan2(b[1],b[0])),half=float(-p[0][-1])))
# During the measured search, actual contact frame rotations recover the lateral offset.
meta['keyq']=binary(np.c_[e.pose_x,e.pose_y,e.pose_a,e.pose_b])
meta.update(thread=verified['first_thread_time_s'],group='D',case=V.name,hz=7680)
from replay_notes import enrich
page_notes=enrich(V,meta)
js=json.dumps(meta,separators=(',',':'),allow_nan=False)
payload=base64.b64encode(gzip.compress(data,compresslevel=3,mtime=0)).decode("ascii")
template=(base/'page.html').read_text()
comment=(base/'THREE_LICENSE.txt').read_text()
template=template.replace('</head>','<!--'+comment+'-->\n</head>')
if not meta['accepted']:template=template.replace('class="ok"','class="ok" style="background:#b65125"')
for mark,value in {'__LABEL__':label,'__CASE__':str(int(r['id'])),'__COUNT__':format(int(r['steps']),','),
       '__TOTAL__':format(meta['end'],'.3f'),'__LIMIT__':str(meta['end']),'__HZ__':str(seek['input_hz']),
       '__META__':js,'__RAW__':payload,'__JS__':(root/'scripts/viewer.js').read_text()}.items():
    if template.count(mark)!=1:raise ValueError(mark)
    template=template.replace(mark,re.sub('</script',lambda m:'<\\/script',value,flags=re.I))
template=template.replace('</body>',page_notes+'</body>')
from replay_notes import title
template=title(template,V)
destination.parent.mkdir(exist_ok=True,parents=True)
with destination.open('x',encoding='utf-8') as f:f.write(template)
print(destination,len(q),'帧，来源 SHA-256',meta['source'])
