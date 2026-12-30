"""One single normal force can carry a torsional moment where obstacles
share active constraints. Check power and generalized reaction in MuJoCo.
"""
from 分离验证 import root,dest,compile_tool,work,np,Path,tempfile,Rotation,emit,digest,json,argparse,sp
from 分离扰动 import alter,permute
from 物理回读 import mj,ct,sdk
def build(tmp):
    f=Path(tmp)/'test.so'
    sp.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(root/'模型'),
        '-I'+str(sdk/'include'),str(Path(__file__).with_suffix('.cpp')),str(sdk/'libmujoco.so.3.3.7'),
        '-Wl,-rpath,'+str(sdk),'-o',str(f)],check=True)
    lib=ct.CDLL(str(f));go=lib.evaluate;go.argtypes=[ct.c_void_p]*4;go.restype=ct.c_int
    return go
def check(asset,out):
    d=np.load(dest/'交界位姿.npz',allow_pickle=False)['frame']
    from 分离扰动 import perturbation_set
    frames=perturbation_set(d)
    with tempfile.TemporaryDirectory()as temp:
        apply=compile_tool(asset,temp);q=apply(frames)
        i=int(np.argmax(abs(q[:,15])));z=q[i];assert z[7]==2 and abs(z[15])>1.e-5
        tests=work(apply,[i],frames,q,80000./12.)
        go=build(temp)
        m=mj.MjModel.from_xml_string('<mujoco><option gravity="0 0 0" cone="elliptic" timestep="0.00005"/><worldbody><geom type="sphere" size="1" pos="0 0 -100"/><body><freejoint/><geom type="sphere" size="20" mass=".02"/></body></worldbody></mujoco>')
        angles=[np.eye(3),*Rotation.random(12,random_state=41).as_matrix()]
        rows=[]
        for k,b in enumerate(angles):
            data=mj.MjData(m);data.qpos[3:]=np.roll(Rotation.from_matrix(b).as_quat(),1)
            data.qvel[:]=[.002,.004,-.003,-.001,.003,.002]
            params=np.r_[z[0],b@z[1:4],b@z[4:7],z[15]].astype('f8')
            raw=np.zeros(19)
            rc=go(m._address,data._address,params.ctypes.data,raw.ctypes.data)
            assert rc==0 and np.isfinite(raw).all(),rc
            expected=np.r_[b@z[1:4],np.cross(z[4:7],z[1:4])+z[15]*z[1:4]]
            err=float(np.max(abs(expected-raw[6:12])));force=float(np.max(abs(expected-raw[13:])))
            power=abs(float(expected@np.array([.002,.004,-.003,-.001,.003,.002]))-raw[12])
            rows.append(dict(rotation=k,active=int(z[7]),arm_mm=z[15],unprojected_mm=np.linalg.norm(raw[3:6]-expected[3:]),
                max_row_error=err,max_solved_error=force,power_error=power))
            assert max(err,force,power)<1.e-8
    emit(out/'法向投影.csv',rows);emit(out/'双面力矩.csv',tests)
    result=dict(sample_index=i,tests=len(rows),input=frames[i].tolist(),solver_arm_mm=z[15],
        maximum_solved_error=max(x['max_solved_error']for x in rows),maximum_power_error=max(x['power_error']for x in rows),
        peak_force_difference_N=max(x['abs_error']for x in tests if len(x['coordinate'])==1),
        peak_moment_difference_Nmm=max(x['abs_error']for x in tests if len(x['coordinate'])==2),source=digest(root/'模型/力矩投影.hpp'))
    print(result)
    (out/'法向投影.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path)
    p.add_argument('--out',type=Path,default=dest);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);check(a.model,a.out)
