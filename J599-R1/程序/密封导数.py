from 轴对称 import *
from scipy.sparse import coo_matrix
out=root/'验证/力学'
def derivative(part):
    a=Solid(part,2,kp=12000.,beta=.25,vol_log=True)
    fld=np.load(root/'构建/FEM'/(part+'_log2')/'field.npz')
    rows=json.loads((root/'构建/FEM'/(part+'_log2')/'curve.json').read_text())
    rng=np.random.default_rng(2545);checks=[]
    for j in [25,60,100,142,160]:
        D=rows[j]['D_mm'];p=fld['coords'][j].copy()
        u=rng.normal(size=p.shape);u[a.fixed]=0;u/=np.linalg.norm(u)
        eps=1.e-7
        # Compare load work at a frozen deformed geometry, including active self-contact.
        E,g,H,info=a.eval(p,D)
        plus=a.eval(p,D+eps,False)[0];minus=a.eval(p,D-eps,False)[0]
        grad=(plus-minus)/(2*eps)
        A=a.constitutive(p);u0=u.ravel()[a.dofs]
        # Exact material second-variation; exclude switches of unilateral constraints.
        B=a.constitutive(p+eps*u);C=a.constitutive(p-eps*u)
        tangent=(A[2]@u0[:,:,None])[:,:,0]
        err=np.max(abs(tangent-(B[1]-C[1])/(2*eps)))/np.max(abs(tangent))
        checks.append(dict(index=j,force_N=info['force_N'],load_difference_N=abs(info['force_N']-grad),tangent_rel=err))
    return checks
c={k:derivative(k) for k in ['lip','ring']}
(out/'密封导数.json').write_text(json.dumps(c,indent=2))
print(max(a['tangent_rel']for l in c.values()for a in l),max(a['load_difference_N']for l in c.values()for a in l))
