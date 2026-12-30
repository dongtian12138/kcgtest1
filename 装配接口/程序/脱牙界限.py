"""A sufficient separation certificate for the two actual thread meshes.
Frame coordinates are recorded after integration. Never move an object or
change a result. Scans and normal forces belong to the preceding step.
"""
from pathlib import Path
import numpy as np
def profiles(path):
    result=[]
    with Path(path).open('rb')as f:
        for k in ('receptacle','sleeve'):
            n,m=map(int,np.fromfile(f,'<i4',2));assert min(n,m)>0
            v=np.fromfile(f,'<f8',3*n).reshape(n,3)
            i=np.fromfile(f,'<i4',3*m).reshape(m,3)
            assert np.isfinite(v).all()and i.min()>=0 and i.max()<n
            rho=np.hypot(v[:,0],v[:,1]);r=rho.min();R=rho.max()
            phi=np.arctan2(v[:,1],v[:,0]);delta=phi[i]-phi[i[:,0],None]
            angle=np.max(np.ptp((delta+np.pi)%(2*np.pi)-np.pi,axis=1))
            assert 0.<angle<np.pi
            # Project every triangle on the bisector of the smallest
            # enclosing azimuth sector. The drop of rho relative to its
            # vertex interpolation is no larger than this sagitta.
            sag=R*(1.-np.cos(.5*angle))+1.e-10
            positive=-v[:,2]
            slope=(positive[rho>R-1.e-6].min()-positive[rho<r+1.e-6].min())/(R-r)
            # At every convex combination of vertices, -z >= k*rho+b.
            intercept=(positive-slope*rho).min()+min(0.,slope)*sag-1.e-10
            result.append(dict(group=k,vertices=n,triangles=m,lower_r=r-sag,upper_r=R+1.e-10,k=slope,
                b=intercept,max_local_abs_z=np.max(abs(v[:,2]))+1.e-10,sector_deg=np.rad2deg(angle),sag_mm=sag))
    assert result[0]['k']>=0. and result[1]['k']<=0.
    return result
def certificate(y,geometry,nominal,back,simple_end):
    shell,nut=geometry;D=y[:,1];play=.5-y[:,2];lateral=y[:,17];theta=y[:,18]
    assert np.all((theta>=0)&(theta<np.pi*.5))and np.all(lateral>=0.)
    si=np.sin(theta);co=np.cos(theta)
    # At a shared projection on the socket's transverse plane,
    # |rho_nut-rho_shell| cannot exceed the lateral offset plus the two
    # errors induced by the tilt. Axial play is signed along the ring axis.
    delta=lateral+(nut['max_local_abs_z']+abs(play))*si+nut['upper_r']*(1.-co)
    slope=shell['k']+nut['k']*co
    lower=np.maximum(shell['lower_r'],nut['lower_r']-delta)
    min_gap=-D+(nut['b']-play)*co-nut['upper_r']*si+shell['b']+nut['k']*co*delta+np.where(
              slope>=0.,lower,shell['upper_r'])*slope
    # Reserve a rounding margin in mm. A non-positive lower bound is
    # inconclusive, not evidence of intersection.
    free=min_gap>1.e-9
    end=1+int(np.flatnonzero(~free)[-1])
    assert back<end<=simple_end and end+1<len(y)
    # Skin-only search candidates are allowed. Penetration or force is not.
    assert not np.any(y[1:,21][free[:-1]])and not np.any(y[1:,6][free[:-1]]>0.)
    return dict(profiles=geometry,disjoint_through_end_step_zero=end,disjoint_through_end_s=y[end,0],
        disjoint_through_end_deg=np.degrees(y[back-1,3]-y[end,3]),steps_later_than_nominal=end-nominal,
        bound_mm=min_gap[end],smallest_positive_mm=min_gap[end:].min(),margin_mm=1.e-9,
        checked_pairs_of_steps=int(np.sum(free[:-1])),positive_forces_after=0,intersections_after=0,
        force_during_nominal_crossing_N=y[nominal,6],positive_steps_after_nominal=int(np.sum(y[nominal+1:,6]>0.)),
        peak_after_nominal_N=y[nominal+1:,6].max(),candidates_after=int(np.sum(y[end+1:,10]>0.)),
        preceding_gap_mm=min_gap[end-1])
def withdrawal(y,model,reverse):
    # All offsets use s from the plug lip, measured towards the cable.
    # The corresponding row is a pose. Check all *following* contact solves.
    D=y[:,1];si=np.sin(y[:,18]);co=np.cos(y[:,18])
    def until(v,check):
        crossing=np.flatnonzero(v>=-1.e-9)
        row=max(reverse,int(crossing[-1]+1)if len(crossing)else reverse)
        assert row+1<len(v)
        return dict(exit_end_s=y[row,0],end_step_zero=row,angle_deg=np.degrees(y[reverse-1,3]-y[row,3]),
            margin_mm=-float(np.max(v[row:])),prior_mm=v[row-1],zero_through_end=not np.any(check[row+1:]),
            nonzero_after_rows=int(np.sum(np.any(check[row+1:]!=0.,axis=1))),
            peak_after_by_column=np.abs(check[row+1:]).max(0).tolist())
    S=model.S;B=model.B
    outer=S['band_outer_r'];edge=S['band_range'][0];assert edge>0. and outer>0.
    band=until(D+outer*si-edge*co,y[:,[15]])
    result=dict(band=band,band_radius=outer,band_front_mm=edge,pin=None)
    if model.npairs:
        import csv
        with (model.model/'contacts.csv').open(encoding='utf-8-sig')as fp:
            row=list(csv.DictReader(fp))
        assert len(row)==128
        reach=max(np.hypot(float(q['socket_x_mm']),float(q['socket_y_mm']))for q in row)
        R=reach+B['pin_d']*.5
        pin=D+R*si-B['pin_z']*co
        result.update(pin=dict(tip_mm=B['pin_z'],radius_mm=R,face_offset_mm=B['socket_face'],
            insulator=until(pin-B['socket_face'],y[:,[8,14,27]]),mouth=until(pin,y[:,[8,14,27]])))
    return result
