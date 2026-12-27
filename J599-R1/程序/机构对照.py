from j599.components import *
from j599.lock import period,profile,sliding_load
from j599.reduced import shield_one
import numpy as np,json
from pathlib import Path
from scipy.optimize import brentq
import pandas as pd
out=data.parent/'验证/力学'
a=np.linspace(.00001,period*.999,257)
cp=sliding_load(a,1.,0.)
cm=sliding_load(a,-1.,0.)
q=detent(a)
assert np.allclose(cp['torque_Nmm'],q['forward_Nmm'])
assert np.allclose(cm['torque_Nmm'],q['reverse_Nmm'])
rng=np.random.default_rng(550182)
t=rng.uniform(-math.pi,math.pi,4000)
w=rng.normal(0.,.75,4000);v=rng.normal(0.,4.,4000)
f=sliding_load(t,w,v)
balance=(f['torque_Nmm']-f['elastic_Nmm'])*w+f['axial_N']*v-f['dissipation_mW']
assert np.min(f['dissipation_mW'])>=0 and abs(balance).max()<1.e-8
t0=sliding_load(a,0.,1.)
guard=pd.read_csv(out/'屏蔽簧压缩_L3.csv')
s=np.linspace(.046,.345,65)
true=np.interp(s,guard.stroke_mm,guard.CCX_N)
lin=np.interp(s,guard.stroke_mm,guard.linear_N)
file=out/'摩擦诊断.json'
results=dict(electric_pawl=dict(n=len(t),minimum_loss_mW=float(min(f['dissipation_mW'])),work_identity_error_mW=float(np.max(abs(balance))),
    axial_slip_range_N=[float(min(t0['axial_N'])),float(max(t0['axial_N']))]),
    shield=dict(max_change_N=float(max(abs(lin-true))),RMS_change_N=float(np.mean((lin-true)**2)**.5)),
    capture=dict(when='Nominal dimensions in centred alignment, no play override',at_D7_85="phase can permit or obstruct motion",at_metal=collar(S['shoulder'],0.)))
file.write_text(json.dumps(results,indent=2))
print(results)
