"""A tilt sensitivity audit with no adaptive controller or motion injection."""
from j599.face_load import *
from j599.grip import read_surface
from 牙面检具 import Pair,writecsv
from pathlib import Path
import json
def read(app):
    d=data.parent/'构建/FEM'/('lip_'+app+'10_n400/curve.json')
    if not d.is_file():return curve('lip_'+app)
    a=json.loads(d.read_text())
    return np.array([[p['D_mm'],p['force_N']]for p in a])
def main():
    tool=Pair([read_surface('socket'),read_surface('core')])
    rows=[]
    for i,w in enumerate((0.,.025,.05,.10,.15,.20,.25,.30,.40,.55)):
        for az in ([0]if i==0 else range(0,360,45)):
            x,y=np.deg2rad(w)*np.array([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))])
            def clash(d):return tool.collide(d,0.,(x,y))
            # Test for metal interference during nominal centered approach.
            radius=config['thread']['external_radius'][0]
            ref=S['shoulder']*np.cos(np.deg2rad(w))-radius*np.sin(np.deg2rad(w))
            near=ref-.012
            pre=any(clash(d)for d in (.90,2.,4.,6.,8.,10.,12.,near))
            over=clash(ref+.012)
            d0,d1=near,ref+.012
            if not pre and over:
                for _ in range(10):
                    mid=(d0+d1)/2
                    if clash(mid):d1=mid
                    else:d0=mid
            for app in ('empty','socket','populated'):
                cols=dict(tilt_deg=w,tilt_axis_deg=az,case=app,gate_collision=pre,post_collision=over,
                   d_mm=None,Fz_N=None,cell_sum_N=None,perimeter_N=None,magnitude_Nmm=None,max_offset_mm=None)
                if not pre and over:
                    D=min(d0,S['shoulder'])
                    c=contact_map(D,ax=x,ay=y,socket_metal=app!="empty",populated=app=="populated",lip_table=read(app))
                    cols.update(d_mm=D,Fz_N=c['Fz_N'],cell_sum_N=c['lip_force_N'].sum(),
                       perimeter_N=c['ring_force_N'].sum(),magnitude_Nmm=np.hypot(c['Mx_Nmm'],c['My_Nmm']),
                       max_offset_mm=np.linalg.norm(c['interface_offset_mm'],axis=1).max())
                rows.append(cols)
        v=[r for r in rows if r['tilt_deg']==w and r['Fz_N']is not None]
        print(w,'feasible',len(v)//3,'first',[(round(r['d_mm'],4),round(r['Fz_N'],3),round(r['magnitude_Nmm'],3))for r in v[:2]],flush=True)
    writecsv(data.parent/'验证/力学/倾斜投影.csv',rows)
if __name__=='__main__':main()
