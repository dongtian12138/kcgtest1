"""How much unmodelled edge rounding would separate a specific TE tip/lobe pair?
This is a fixed-pose separating-axis certificate. No softening or smoothing
is added to any simulation. The bound only applies to this local pair.
"""
from pathlib import Path
from scipy.optimize import brentq
import json,sys,numpy as np,mujoco as mj
root=Path(__file__).resolve().parents[1]
S=json.loads((root.parent/'TE-D38999-J35-M3/模型/spec.json').read_text())['shell']
R=S['ring_out'];w=S['grip']['cut_width']/2
def verify(folder,tree=None):
    tree=tree or root/'验证'
    meta=json.loads((tree/'极值面'/(folder.name+'.json')).read_text())
    assert meta['model']=='TE'
    m=mj.MjModel.from_binary_path(str(folder/'start/live.mjb'));d=mj.MjData(m)
    with np.load(folder/'start/carry.npz')as p:mj.mj_setState(m,d,p['live'],mj.mjtState.mjSTATE_INTEGRATION)
    q=np.memmap(folder/'finish/trajectory.csv.poses',mode='r',dtype='<f8').reshape(-1,m.nq+1)
    d.qpos[:]=q[meta['peak_index']-1,1:];mj.mj_kinematics(m,d);mj.mj_fwdPosition(m,d)
    event=next(it for it in meta['rows'] if it['index']==0)
    assert abs(event['end_time_s']-q[meta['peak_index'],0])<1.e-7
    witness=[]
    ring=m.body('ring').id
    def vertices(name):
        i=m.geom(name).id;mesh=m.geom_dataid[i];p=m.mesh_vertadr[mesh]
        v=m.mesh_vert[p:p+m.mesh_vertnum[mesh]].astype(float)
        v=v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
        return ((v-d.xpos[ring])@d.xmat[ring].reshape(3,3)*[-1.,1.,-1.])[:,:2]
    for c in event['pairs']:
        for g in c['collision']:
            if abs(g['tangential'])<.95 or abs(g['axial'])>1.e-6:continue
            point=np.array(g['point_mm']);v=point[:2]/g['radius_mm']
            phi=np.arctan2(*v[::-1]);axis=np.rint(4*phi/np.pi)*np.pi/4
            ex=np.array([np.cos(axis),np.sin(axis)]);ey=np.array([-ex[1],ex[0]])
            ey*=np.sign(ey@v)
            n=g['radial']*v+g['tangential']*np.array([-v[1],v[0]])
            n/=np.linalg.norm(n);nx=n@ex;ny=n@ey
            assert nx>0 and ny<0 and abs(point[:2]@ey-w)<1.e-5
            assert S['grip']['full_diameter_from']<point[2]<S['grip']['full_diameter_to']
            hand=min(vertices(c['finger'])@n);shell=max(vertices(c['sleeve'])@n)
            assert abs(hand-shell-g['gap_mm'])<1.e-6
            # Slot side y=w, original outer circle x²+y²=R².
            # A tangent round fits in this lobe and leaves its outer diameter
            # and the flat unchanged. The support acts on the new arc.
            def margin(r):
                cx=np.sqrt((R-r)**2-(w+r)**2);cy=w+r
                assert np.arccos(cx/(R-r))>np.arctan2(ny,nx)>-np.pi/2
                return float(hand-(nx*cx+ny*cy+r))
            assert abs(margin(0.)-g['gap_mm'])<2.e-6
            zero=brentq(margin,0.,.24)
            sweep=[dict(radius_um=t,normal_gap_bound_um=1000*margin(t*.001))for t in (0,1,2,3,5,10,25,50,75,100,150,200)]
            witness.append(dict(finger=c['finger'],sleeve=c['sleeve'],finger_support_mm=hand,shell_support_mm=shell,normal_xy=[nx,ny],
                nominal_projected_gap_um=1000.*(hand-shell),sufficient_radius_um=1000*zero,sweep=sweep))
            print(folder.name,round(1000*(hand-shell),5),round(1000*zero,4),round(1000*margin(.005),4),flush=True)
    assert witness
    dest=tree/'槽口';dest.mkdir(exist_ok=True,parents=True)
    (dest/(folder.name+'.json')).write_text(json.dumps(dict(trial=folder.name,peak_s=event['end_time_s'],
        main_radius_mm=R,slot_half_mm=w,reference_normal_N=event['normal_N'],simultaneous_pairs=len(event['pairs']),witness=witness),indent=2))
if __name__=='__main__':
    import argparse
    cmd=argparse.ArgumentParser()
    cmd.add_argument('--evidence',type=Path,default=root/'验证')
    cmd.add_argument('runs',nargs='+',type=Path);a=cmd.parse_args()
    for run in a.runs:verify(run,a.evidence)
