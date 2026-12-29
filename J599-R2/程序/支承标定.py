"""Reduce 3D washer calculations with the real annular support to an energy term.
No experiment data are used. Here 'calibration' refers to FE model reduction only.
"""
from j599 import config,data
from pathlib import Path
import math,numpy as np,csv,json,shutil
root=data.parent;fem=root/'构建/FEM';out=data/'力学';dest=root/'验证/力学'
z0=config['ratchet']['wave_low']-config['shell']['collar_z'][3]
def solved(tag):
    a=fem/('wave_'+tag)
    p=json.loads((a/'params.json').read_text());x=np.loadtxt(a/'load.csv',delimiter=',',skiprows=1)
    assert x[-1,0]>=p['travel']-1.e-7 and x[:,3].max()<.005 and min(p['min_inner_clearance_mm'],p['min_outer_clearance_mm'])>0,tag
    return x,p
def project(model,branch,X,offset,k=None):
    # g = setback + .05 + low-inner-rim displacement, where the final
    # term is always nonpositive. Stored energy when g < 0 is k*g*g/2.
    length=model[:,0];h=model[:,9];i=np.clip(np.searchsorted(length,X,side='right')-1,0,len(length)-2)
    slopes=np.diff(h)/np.diff(length)
    rise=np.maximum(-offset-z0-np.interp(X,length,h),0.)
    target=np.interp(X,branch[:,0],branch[:,8])
    if k is None:k=rise@target/(rise@rise)
    SHARE=rise*k
    predicted=np.interp(X,length,model[:,1])-slopes[i]*SHARE
    ref=np.interp(X,branch[:,0],branch[:,1])
    return dict(k_N_mm=float(k),peak_total_error_N=float(abs(predicted-ref).max()),
       peak_share_error_N=float(abs(SHARE-target).max()),reference_max_N=float(max(ref)),
       peak_total_error_relative_to_max=float(abs(predicted-ref).max()/max(ref)),gap_mm=offset+z0,
       end_share_N=float(target[-1]),peak_transfer_N=float(max(SHARE)))
def main():
    ranges={}
    for key in ('b_rim_stop_fine','c_rim_fine','c_rim_stop_fine','d_rim_fine','d_rim_stop_fine','c_rim_expanded'):
        x,p=solved(key)
        p['force_at_055_08_N']=np.interp([.55,.80],x[:,0],x[:,1]).tolist()
        p['peak_transfer_at_pose_N']=float(np.interp(.80,x[:,0],x[:,8])) if x.shape[1]>8 else None
        ranges[key]=p
    a,d=solved('d_rim_fine');b,e=solved('d_rim_stop_fine')
    assert np.allclose(a[:,8],0) and a[:,3].max()<.005
    # Fit only where a tooth can bring the inner rim to the shoulder,
    # with a small allowance for flying off a crest. Pressure away from
    # this range can only occur with substantial axial setback.
    t=np.linspace(0.,.88,353)
    base=project(a,b,t,0.)
    checks={'fit':base}
    for key,offset in [('c_rim_stop_fine',0.),('c_rim_minus5',-.005),('c_rim_plus10',.010),('c_rim_plus30',.03)]:
        q,p=solved(key);assert abs(p['shoulder_clearance_mm']-(z0+offset))<1e-8
        checks[key]=project(a,q,t,offset,k=base['k_N_mm'])
    vals=dict(clearance_mm=z0,k_N_mm=base['k_N_mm'],nominal_preload_N=d['preload_N'],end_at_nominal_tooth_N=e['peak_nominal_tooth_N'],
       source='Calculated, not measured. Annular compression plus unilateral support at core shoulder.',
       compression_table='spring.csv',fe_calibration_max_mm=.88)
    (out/'washer.json').write_text(json.dumps(vals,indent=2))
    (dest/'实际台阶支承.json').write_text(json.dumps(dict(cases=ranges,check=checks),indent=2))
    shutil.copyfile(fem/'wave_d_rim_fine/load.csv',out/'spring.csv')
    print(vals);print(checks)
if __name__=='__main__':main()
