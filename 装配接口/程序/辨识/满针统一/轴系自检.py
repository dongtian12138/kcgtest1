"""Independent SO(3) checks for the handoff correction.
Only tests algebra. No additional mechanical trials or passing grades."""
from 轴系短段 import *
from scipy.spatial.transform import Rotation
import ast

def validate(v):
    q=cmodel(v);base=q/'finish/cable_view.py';text=revised(base.read_text())
    main=sha(base);host=spec(v)
    assert main==host['assembly']['finish/cable_view.py']
    tree=ast.parse(text)
    node,=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='compensate']
    code=compile(ast.Module(body=[node],type_ignores=[]),'<delivered formula>','exec')
    env=dict(np=np);exec(code,env)
    solve=env['compensate']
    anchored=np.array([[0,0,0],[0,0,180],[.8,-.4,-158.5],
           [.8,-.4,0],[.8,-.4,180],[.8,-.4,-180],[0,1,90],[1,0,-90]],dtype=float)
    rng=np.random.default_rng(20270102)
    # Cover arbitrary steering angles, crossing zero, +/-180 and wraps.
    u=rng.uniform([-10.,-10.,-720.],[10.,10.,720.],(65536,3))
    deg=np.vstack([anchored,u]);N=len(deg)
    raw=rng.normal(size=(N,28));raw[:,2]=1.;raw[:,6:9]=np.deg2rad(deg)
    a=np.array([solve(p)for p in raw]);raw2=np.zeros_like(raw);raw2[:,2]=1;raw2[:,6:9]=raw[:,6:9]
    b=np.array([solve(p)for p in raw2])
    assert np.array_equal(a,b)
    forward=Rotation.from_euler('XYZ',raw[:,6:9])
    required=forward.inv().apply([0.,0.,1.])
    rolls=rng.uniform(-2*np.pi,2*np.pi,N)
    relative=Rotation.from_euler('XYZ',np.c_[a,rolls])
    actual=relative.apply([0.,0.,1.])
    error=np.linalg.norm(actual-required,axis=1)
    check=forward.apply(actual)
    component=np.linalg.norm(check-[0.,0.,1.],axis=1)
    assert max(error.max(),component.max())<4e-15
    # With two nonzero inclinations, ordered XYZ rotations do not
    # commute even at zero yaw. Only single-axis negation is exact.
    for tilt in [(1.,0.),(0.,1.)]:
        r=raw[0].copy();r[6:9]=np.deg2rad([*tilt,0.])
        assert np.max(abs(solve(r)+r[6:8]))<1e-14
        r[8]=np.pi
        assert np.max(abs(solve(r)-r[6:8]))<1e-14
    assert np.max(abs(a[4]-a[5]))<1e-14
    assert np.allclose(a[4],-a[3],rtol=0,atol=1e-14)
    invalid=raw[0].copy()
    for missing in [True,False]:
        invalid[2]=0 if missing else 1;invalid[6]=0 if missing else np.pi
        try:solve(invalid)
        except ValueError:pass
        else:raise AssertionError('invalid orientation accepted')
    target=hashlib.sha256(text.encode()).hexdigest()
    trials=[]
    for x in sorted((D/v/'轴系短段/axes').glob('*/登记.json')):
        a=read(x)
        assert a['policy']['control']==target and a['policy']['original_control']==main
        trials.append(dict(registered=sha(x),name=x.parent.name))
    data=dict(base=v,firmware_before=main,firmware_proposed=target,algebra_only=True,
              scored=False,official=False,seed=20270102,cases=N,random=N-len(anchored),
              tilt_limits_deg=[-10,10],heading_limits_deg=[-720,720],
              exact_cases_deg=anchored.tolist(),direct_error_max=float(error.max()),
              composed_normal_error_max=float(component.max()),inactive_fields_equal=True,
              branch_and_zero_tests=True,observed_launches=trials,source=sha(Path(__file__)))
    write(O/v/'轴系自检.json',data)
    print(v,N,data['direct_error_max'],data['composed_normal_error_max'],target)
if __name__=='__main__':assert __debug__;validate(sys.argv[1])
