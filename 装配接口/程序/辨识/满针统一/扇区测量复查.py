"""Perturb the estimation template only, never any simulated connector.
All recorded observations are evaluated before using a reference pose.
The camera evidence affects grasp scheduling alone. No release test here.
"""
from 图像独立回读 import *
from 外环角观测 import rotz
import collections
from 五版 import S5
def valid(q,noise):
    views=q['views']
    return bool(q['valid'] and len(views)==2 and all(
        'angle'in v and v['peak']>.5 and v['contrast']>1.5/math.sqrt(v['samples']) and v['residual']<2.*noise
        for v in views.values()) and abs(period(views['wrist']['angle']-views['fixed']['angle']))<.92)

def fitted(args,kind):
    from twin import rays
    from twin.data import surface
    v,f=surface('nut')
    v=v.astype(float).copy();r=np.linalg.norm(v[:,:2],axis=1)
    if kind=='smooth':
        # V roots are straight segments joining two bevels. Their
        # endpoints lie on the bevel surface. A pure radius projection
        # to the local bevel is therefore a no-op. Move both endpoints
        # to the full-radius tangencies while keeping the broad flats.
        z=-v[:,2]-.525
        angle=np.rad2deg(np.arctan2(v[:,1],v[:,0]))%45.
        sector=np.abs(angle-15.)<=7.*1.98+.92+.001
        edge=sector&(r>23.64)&(z>7.18)&(z<16.12)
        target=np.clip(z,7.54,15.88)
        mask=edge&(np.abs(r-24.)>.001)
        assert mask.sum()>500 and np.count_nonzero(mask&(r<23.65))>=240
        orig=v.copy()
        v[mask,:2]*=(24./r[mask])[:,None]
        v[mask,2]=-target[mask]-.525
        assert np.linalg.norm(v-orig,axis=1).max()>.35
    elif kind in ('wide','narrow'):
        mask=(r>21.25)
        v[mask,:2]*=((r[mask]+(.1 if kind=='wide'else-.1))/r[mask])[:,None]
    else:raise ValueError(kind)
    return (*args[:3],rays.Mesh(v,f))

def stress(kind):
    assert kind in ('smooth','wide','narrow')
    nominal=load('P56');args=fitted(nominal,kind)
    root=D/'持握观测/独立图像/rough';r=read(root/'fit.json');found=[]
    for x in r:
        name=root/(x['snapshot']+'.npz');assert sha(name)==x['measurement']
        p=paths(x['v'],x['t'])[0]
        empty=img(p/'pickup/depth.npz','fixture')
        views={k:img(name,k)for k in ['fixed','wrist']}
        q=infer(empty,views,*args,noise=x['noise'][0])
        found.append(dict(snapshot=x['snapshot'],status=q))
    write(root/(kind+'.json'),found)
    print(kind,len(found))

def report():
    import 外环角观测 as estimator
    home=D/'持握观测/独立图像'
    results=[];ident=None
    for key in ('original','rough','smooth','wide','narrow'):
        p=home/('original'if key=='original'else'rough')
        doc=read(p/'check.json')
        assert doc['method']==sha(Path(estimator.__file__)) and not doc['physics']
        if key in ('rough','original'):q=read(p/'fit.json')
        elif (p/(key+'.json')).exists():q=read(p/(key+'.json'))
        else:continue
        lookup={m['snapshot']:m['status']for m in q}
        items=[]
        for z in doc['images']:
            assert z['snapshot']in lookup
            value=lookup[z['snapshot']]
            ok=valid(value,z['noise'][0])
            if key in ('rough','original'):assert value==z['status']
            err=float(period(value['phase']-z['reference']))if value['valid']else None
            items.append(dict(t=z['t'],v=z['v'],origin=z['variant'],action=z['action'],signal=z['unit'],point=z['snapshot'],
                image=z['measurement'],usable=ok,error_deg=err,observation=value.get('phase'),estimate=value['views']))
        if ident is None:ident=set(lookup)
        assert set(lookup)==ident
        errors=[abs(x['error_deg'])for x in items if x['usable']]
        delta=np.quantile(errors,[.5,.9,1.]).tolist()if errors else None
        print(key,'usable',len(errors),'of',len(items),'angle errors',np.round(delta,4)if errors else None)
        results.append(dict(key=key,n=len(items),used=len(errors),quantiles=delta,discrepancy_over_half_flute=sum(i>.92 for i in errors),
             observation_only=True,elapsed_max_s=max(r['elapsed']for r in doc['images'])if key in ('original','rough')else None,
             input=sha(p/'check.json'),cases=items))
    write(O/'视觉落指/深度观测.json',dict(trials=results,control=sha(Path(estimator.__file__)),reader=sha(Path(__file__)),
                    training_pose='P56 ground C_L01 loaded start',nominal_period=45.,independent_runs=False))
if __name__=='__main__':
    assert __debug__
    for a in sys.argv[1:]:stress(a)
    report()
