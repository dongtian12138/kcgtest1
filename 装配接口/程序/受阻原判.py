"""Audit B4 stops from packets, then independently inspect post-hoc key contacts.
Compiles the frozen unmodified controller. Full pose and loads are never replay inputs.
"""
import numpy as np
from pathlib import Path
import subprocess as sp,sys,os,json,hashlib,tempfile,argparse
root=Path(__file__).resolve().parents[1]
def read(f):return json.loads(f.read_text())
def digest(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def audit(folder,dest):
    fixture=read(folder/'model_provenance.json')
    tag=fixture['target']
    controller=folder/'control'
    seek=controller/'seek.hpp'
    assert 'sign*(in.position[5]-tried_angle)<.5*cfg.bypass_deg*deg' in seek.read_text()
    run=dest/'start'
    src=read(dest/'input.json')['source']
    assert src['control/seek.hpp']==digest(seek)
    assert all(src['control/'+p.name]==digest(p) for p in controller.glob('*.hpp')if 'control/'+p.name in src)
    z=np.load(run/'packets.npz')
    inp=z['samples'];cmd=z['actions'];config=z['config'];n=len(cmd)
    assert inp.shape==(n,18)and cmd.shape==(n,10) and np.array_equal(inp[:,0],np.arange(n))
    with tempfile.TemporaryDirectory()as td:
        f=Path(td)/'verify'
        sp.run(['g++','-O3','-fno-fast-math','-std=c++17',controller/'replay.cpp','-o',f],check=True)
        output=sp.run([f],input=config.tobytes()+inp.tobytes(),stdout=sp.PIPE,check=True).stdout
    assert output[:cmd.nbytes]==cmd.tobytes()
    end=str(z['outcome'].item())
    assert output.endswith(end.encode('ascii')) and end==read(dest/'result.json')['reason']
    # The following evidence is unavailable to the code above.
    with np.load(run/'tap.npz') as t:a=dict(zip(t['columns'],t['values'].T))
    same=np.column_stack([a['encoder_'+j]for j in 'xyzabc'])
    assert len(a['step'])==n and np.array_equal(same,inp[:,3:9])
    assert np.array_equal(cmd[:,0],a['stage'])
    first=read(run/'start.json');d=first['log'];case=first['case']
    assert end==d['reason'] and float(config[6])==1./240.
    S=read(root.parent/('TE-D38999-J35-M3' if tag=='TE' else 'J599-R2')/'模型/spec.json')['shell']
    axes=np.array(S['N_angles_deg']);natural=axes[[3,2,1,0,4]]
    def event(i):
        phi=np.degrees(a['pose_c'][i])
        force=[a['key'+str(j)][i]for j in range(5)]
        detail=[]
        for j in range(5):
            if force[j]<=0.:continue
            delta=(natural[j]+phi-axes+180)%360-180
            k=np.argmin(abs(delta))
            detail.append(dict(key=j,key_center_deg=float(natural[j]),closest_slot_deg=float(axes[k]),
                angle_difference_deg=float(delta[k]),normal_N=float(force[j])))
        return dict(packet=int(i),s=float(a['step'][i]/1920),wrist_encoder_deg=float(np.degrees(inp[i,8])),
            command_deg=float(np.degrees(cmd[i,6])),true_yaw_deg=float(phi),depth_mm=float(-a['pose_z'][i]),
            x_mm=float(a['pose_x'][i]),y_mm=float(a['pose_y'][i]),checks=detail)
    terminal=event(n-1)
    r=dict(source=digest(seek),packet_sha=digest(run/'packets.npz'),actions_sha=hashlib.sha256(cmd.tobytes()).hexdigest(),
        outcome=end,unchanged_sensor_only_replay=True,count=n,peak_depth_mm=d['max_depth'],terminal=terminal)
    if end=='REPEATED_CATCH':
        assert config[7]==1 and case['defer_first']==1
        transition=np.flatnonzero((cmd[:-1,0]==6)&(cmd[1:,0]==9))+1
        assert len(transition)==1
        first_i=transition[0];v=event(first_i)
        assert abs(d['reversal_s']-v['s'])<1.e-7
        turn=int(np.argmin(cmd[:,6]))
        assert first_i<turn<n-1 and cmd[turn,6]<np.radians(-38.9)
        assert cmd[-2,0]==6 and cmd[-1,0]==8
        diff=terminal['wrist_encoder_deg']-v['wrist_encoder_deg']
        half=.5*case['bypass_deg']
        assert diff<half and abs(diff)>half
        r.update(previous=v,opposite_end=event(turn),sign_at_both=1,
            signed_delta_deg=diff,control_test_lt_deg=half,
            true_yaw_delta_deg=terminal['true_yaw_deg']-v['true_yaw_deg'],
            distance_from_return_deg=terminal['wrist_encoder_deg']-np.degrees(inp[turn,8]))
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/静摩擦/中止')
    a=p.parse_args()
    x=audit(a.build.resolve(),a.trial.resolve())
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(a.trial.name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(a.trial.name,x['count'],x['outcome'],x.get('signed_delta_deg'),x['terminal']['checks'])
