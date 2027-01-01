"""Independent m10 calibration and comparison. No timing or torque inputs.
The geometry-dependent break separates the returned common elastic branch
from states that still remember a deeper insertion. It moves with the prior
maximum. Neither the sign of a reaction nor that of the work sets this break.
"""
from 材料参数 import *
sys.path.insert(0,str(root))
from 记忆接触 import Contact
import csv
n=B['count']
def rows(v,mesh=10):
    ref=np.load(data/('L10_'+v+'.npz'))
    up=ref['up'];down=ref['down']
    tab=np.loadtxt(data/('lip_'+v+'.csv'),delimiter=',',skiprows=1)
    assert np.max(abs(tab[:,:3]-up[:,:3]))<1.e-8 and np.max(abs(tab[:,3:]-down[:,1:3]))<1.e-8
    q=[]
    for spec in json.loads((data/('L10_'+v+'.json')).read_text()):
        j=spec['index'];name='%s_i%03d_k1'%(v,j)
        path=samples/(name+'.npz');source=v
        if spec['role']=='whole_cycle':
            z=down
            source='original_m10'
        else:
            if v=='socket' and spec['role']=='training' and not path.is_file() and spec['target_mm']<14.78:
                # Both problems are identical before the free edge even reaches
                # the metal hood. Check archived fields, not just shell labels.
                a=np.load(data/'L10_empty.npz')
                assert np.array_equal(a['x%d'%j],ref['x%d'%j])
                assert np.max(a['deepest'][:j+1])<B['cup_entry']
                source='empty_shared_below_hood'
                path=samples/('empty_i%03d_k1.npz'%j)
            if not path.is_file():continue
            raw=np.load(path)
            z=raw['v'][::-1]
            assert z.shape[0]==j+1 and np.max(abs(z[:,0]-up[:j+1,0]))<1.e-10
        q.append(dict(**spec,source=source,return_path=z))
    return sorted(q,key=lambda r:r['index']),up,tab
def build_model(v,training,up,tab,mode='registered'):
    start=float(tab[0,0]);M=[start];R=[start];K=[np.zeros(len(up))]
    logs=[]
    for r in training:
        if r['role']=='leave_out':continue
        j=r['index']
        m=r['turn_D_mm']
        z=r['return_path']
        d=up[:j+1,0]
        deficit=up[:j+1,1]-z[:,1]
        energy=up[:j+1,2]-z[:,2]
        close=(abs(deficit)<=5.e-6)&(abs(energy)<=1.e-9)
        split=j if close.all() else max(0,int(np.where(~close)[0][0])-1)
        delta=np.zeros(len(up))
        if r['role']=='whole_cycle':
            # Preserve the exact archived loading/unloading table at full depth.
            delta=tab[:,1]-tab[:,3]
        elif split==j:
            # Verified reversible path: use a single elastic branch. Preserve
            # its actual signed integral and both residuals in the diagnostics.
            pass
        else:
            # Only unloaded states indistinguishable from the reference are
            # shared. In the remaining interval all signed differences survive.
            delta[split+1:j+1]=deficit[split+1:]
        assert abs(delta[j])<1.e-7
        delta[j]=0.
        M.append(m);R.append(float(d[split])if mode=='registered'else start);K.append(delta)
        logs.append(dict(target_mm=r['target_mm'],M_mm=float(m),elastic_rejoin_mm=float(d[split]),source=r['source'],
          raw_work_Nmm=float(trapz(deficit,d)*n),table_work_Nmm=float(trapz(delta[:j+1],d)*n),
          max_raw_on_shared_force_N=float(max(abs(deficit[:split+1]))*n),
          max_raw_on_shared_energy_Nmm=float(max(abs(energy[:split+1]))*n),
          min_raw_deficit_N=float(min(deficit)*n),min_deficit_N=float(min(delta)*n),
          min_loading_N=float(min(up[:j+1,1])*n),min_return_N=float(min(z[:,1])*n),return_min_at_mm=float(d[z[:,1].argmin()])))
    law=Contact(tab[0,0],tab[-1,0],tab[:,1],M,R,K)
    return law,logs
def estimate(tag,kind,curve,spec,x):
    D=x[:,0];M=float(D[-1])
    observed=x[:,1]*n
    estimated=curve.branch(D,M)*n
    old=np.interp(D,curve.D,curve.L)*n
    resid=estimated-observed
    err0=old-observed
    z=int(np.argmax(abs(resid)))
    pit=int(np.argmin(np.diff(observed)));pit2=int(np.argmin(np.diff(estimated)))
    at=float((D[pit]+D[pit+1])*.5);at2=float((D[pit2]+D[pit2+1])*.5)
    return dict(variant=tag,scheme=kind,target_mm=spec['target_mm'],turn_mm=M,
                points=len(x),observed_min_N=float(min(observed)),predicted_min_N=float(min(estimated)),
                observed_loop_Nmm=float(trapz(old-observed,D)),predicted_loop_Nmm=curve.cycle(M)*n,
                max_error_N=float(abs(resid[z])),max_error_at_mm=float(D[z]),
                rms_error_N=float(np.sqrt(np.mean(resid**2))),signed_mean_N=float(np.mean(resid)),
                old_rms_N=float(np.sqrt(np.mean(err0**2))),old_max_error_N=float(max(abs(err0))),
                p95_abs_error_N=float(np.percentile(abs(resid),95)),abs_area_error_Nmm=float(trapz(abs(resid),D)),
                strongest_negative_jump_obs_mm=at,strongest_negative_jump_pred_mm=at2,step_location_diff_um=1000*(at2-at))
def header(v,law):
    with (out/('lip10_'+v+'.hpp')).open('w')as f:
        f.write('#pragma once\n#include "../lip10.hpp"\nnamespace lip10 { namespace '+v+' {\n')
        for name,vals in [('load',law.L),('peak',law.M),('release',law.R),('deficit',law.K)]:
            f.write('inline constexpr double '+name+'[] = {\n')
            a=vals.ravel()
            for j in range(0,len(a),8):f.write('  '+','.join(format(x,'.17g')for x in a[j:j+8])+',\n')
            f.write('};\n')
        f.write('inline constexpr Table model{%.17g,%.17g,%d,%d,load,peak,release,deficit};\n'%
                (law.start,law.end,len(law.M),len(law.L)))
        f.write('}}\n')
def evaluate(v,publish=False):
    paths,up,tab=rows(v)
    z=[r for r in paths if r['role']!='leave_out']
    hold=[r for r in paths if r['role']=='leave_out']
    runs=[]
    for mode in ('registered','uniform'):
        law,info=build_model(v,z,up,tab,mode)
        if publish and mode=='registered':
            assert len(info)>2 and info[0]['target_mm']==14.59
            law.save(out/('local_lip_'+v+'.npz'))
            header(v,law)
            dump(result/('训练节点_'+v+'.json'),info)
        for test in hold:
            runs.append(estimate(v,mode,law,test,test['return_path']))
    return runs
def write(path,a):
    if not a:return
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n')
        w.writeheader();w.writerows(a)
if __name__=='__main__':
    tags=['empty','socket'] if '--A'not in sys.argv else ['empty']
    rows0=[]
    for v in tags:rows0+=evaluate(v,'--publish' in sys.argv)
    write(result/'留出试验.csv',rows0)
    for r in rows0:print(r['variant'],r['scheme'],r['turn_mm'],round(r['rms_error_N'],3),round(r['old_rms_N'],3))
