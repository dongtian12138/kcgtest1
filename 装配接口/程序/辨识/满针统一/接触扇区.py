"""Independent after-action diagnostic. Ring coordinates, poses, loaded
forces, split torque and measured body movement are not controller inputs.
Only sample completed forward actions. Keep packet time history local.
"""
from 进度 import *
from 起扣复现 import pilot
from 封存 import archive
import mujoco as mj
import io
def get(v,path,width,item=8):
    if path.is_file():return raw(path,width,item)
    if item==8:return pilot(v,path,width)
    q=read(D/v/'试段存储/清单.json')[path.relative_to(D/v).as_posix()]
    t=io.BytesIO();archive.unpack(q,t)
    return np.frombuffer(t.getbuffer(),dtype='<f4').reshape(-1,width)
def series(v,t,folder,angles):
    f=D/v/folder/'记录';p=paths(v,t)[0]
    rows=lines(f/'trace.csv.forces')
    # Avoid reading any partial active action.
    ev=lines(f/'trace.csv.qualification')
    ids={int(x['turn'])for x in ev}
    config=read(f.parent/'登记.json')
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(m)
    axis=m.body('ring').id;hand=m.body('frozen_hand').id
    g=get(v,f/'trace.csv.guard',78);s=get(v,f/'trace.csv.sensing',14)
    q=get(v,f/'trace.csv.poses',31);w=get(v,f/'digits.f32.split',24,4)
    b=get(v,f/'2.f64',22);h=get(v,f/'thread.f64',18)
    offset=0
    for r in rows:
        a=int(r['index']);k=offset
        if a<0:continue
        n=int(r['steps']);offset+=n
        if a not in angles or int(r['act'])!=6 or a not in ids:continue
        assert a>0 and offset<=min(len(q),len(b),len(w),len(h))
        start,end=np.searchsorted(g[:,1],[a,a+1])
        assert (g[start:end,:2]==s[start:end,:2]).all()
        # Sample at ends of common packet-aligned 100 ms intervals.
        # sensor ticks are absolute. A grip may begin mid-packet.
        first_index=int(g[start,0])-k
        before=int(r['steps'])-int(next(q['steps']for q in rows if int(q['index'])==a))
        assert before==0
        remaining=n-32*(end-start-1)
        # End phase relative to the terminal packet is derived from the
        # logged turn's terminal step. Handle both 0 and 1-indexing.
        policy=next(x for x in lines(f/'trace.csv.policy')if int(x['index'])==a and x['record']=='turn')
        last=int(policy['step'])
        idx=offset-1-(last-g[start:end,0]).astype(int)
        assert idx[0]>=k-1 and idx[0]<=k+32 and idx[-1]<offset
        angles0=[]
        for i in idx:
            d.qpos[:]=q[i,1:]
            mj.mj_kinematics(m,d)
            rel=d.xmat[axis].reshape(3,3).T@d.xmat[hand].reshape(3,3)
            angles0.append(math.degrees(math.atan2(rel[1,0],rel[0,0]))%45.)
        g0=g[start:end];w0=w[k:offset].reshape(n,3,8)[:,::-1].astype(float)
        tq=.001*b[k:offset,[20,14,8]]
        assert abs(tq+w0[:,:,2]+w0[:,:,3]).max()<2e-6
        geometric=-w0[:,:,2];sliding=-w0[:,:,3]
        z0=idx[24:]-k+1
        assert z0.min()>=768
        def ma(x):
            sums=np.cumsum(np.vstack([np.zeros(3),x]),axis=0)
            return (sums[z0]-sums[z0-768])/768.
        f0=b[k:offset,[19,13,7]]
        comp=ma(geometric);fric=ma(sliding)
        loc=np.asarray(angles0)[24:];M=ma(tq).sum(1)
        real=np.degrees(b[idx[24:],3]-b[idx[24:]-768,3])
        F=ma(f0)
        sense=g0[:,10:13][:,::-1]+np.array([0,.095,0])
        rad0=162.8*(sense-.655)
        arm_roll=s[start:end,5]
        root=g0[:,16:19][:,::-1];lat=g0[:,46:49][:,::-1]
        normal=g0[:,43:46][:,::-1]
        effort=lat-.45*normal
        weak=np.argmin(comp,axis=1)
        top=int(np.argmax(M))
        lab=f'{v}_{t}_{folder.replace("/","-")}_{a}'
        out=D/'持握观测'/f'{lab}.npz';out.parent.mkdir(exist_ok=True)
        record=dict(case=t,v=v,path=folder,grip=a,start=sha(f/f'trace.csv.at_{a}'),source=sha(f.parent/'登记.json'),
            step_start=k,steps=n,entry_deg=angles0[0],crest_deg=loc[top],end_deg=angles0[-1],initial_mm=h[k,16],end_mm=h[offset-1,16],
            peakNm=M[top],normal=comp[top].tolist(),friction=fric[top].tolist(),wrist=arm_roll[0]-arm_roll[-1],
            roll=np.degrees(b[offset-1,3]-b[k,3]),loaded=int((M>1.35).sum()),evidence=lab,
            max_N=f0.max(0).tolist(),events=[x for x in lines(f/'trace.csv.events')if int(x['index'])==a])
        data=dict(phase=loc,torque=M,normal=comp,friction=fric,mean=F,rotation=real,arm=arm_roll[24:],
            tip=sense[24:],radius=rad0[24:],bend=root[24:],excess=effort[24:],angle0=angles0[0])
        if not out.exists():np.savez_compressed(out,**data)
        with np.load(out)as u:
            for key,x in data.items():assert np.array_equal(x,u[key])
        yield record
def run():
    sets=[
      ('P55','C_L05','试段/monotone_stop/C_L05_178_228',[178,193,208,223]),
      ('P56','C_L01','试段/monotone_stop/C_L01_178_213',[178,193,208]),
      ('P56','C_L01','抵肩窗口/near/monotone_stop_direct_198',[193]),
      ('P57','C_L13','同抓/continuous_drive/flank_span/C_L13_223_243',[223,238]),
      ('P58','C_L03','试段/monotone_stop/C_L03_178_243',[178,193,208,223,238]),
      ('P58','C_L03','试段/flank_span/C_L03_178_213',[178,193,208]),
      ('P56','C_L01','试段/seal_mode/C_L01_178_198',[178,193]),
      ('P55','C_L05','试段/seal_mode/C_L05_178_213',[178,193,208]),
      ('P59','C_L17','试段/seal_mode/C_L17_178_213',[178,193,208]),
      ('P57','C_L13','同抓/continuous_drive+flank_span/prewind/C_L13_224_243',[238])]
    summary=[]
    for v,t,where,angles in sets:
        d=D/v/where/'记录'
        if not (d/'trace.csv.forces').exists()or not lines(d/'trace.csv.qualification'):continue
        for z in series(v,t,where,angles):
            print(t,z['grip'],where.split('/')[-2],np.round([z[k]for k in ('entry_deg','crest_deg','end_deg','peakNm','end_mm','wrist','roll')],2),np.round(z['normal'],2))
            summary.append(z)
    write(D/'持握观测/记录.json',summary)
if __name__=='__main__':assert __debug__;run()
