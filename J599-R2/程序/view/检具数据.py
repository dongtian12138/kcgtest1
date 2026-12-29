"""Use the FEM boundary at every recorded station for the one-cavity view."""
import math,json
from pathlib import Path
import numpy as np
from j599 import config,data
from j599.ratchet import lift
from j599.dynamics import Setup,initial
root=data.parent;B=config['contact']
def sweep(rz,n,split=False):
    """Revolve a meridian. The outer face normal follows the boundary orientation."""
    rz=np.asarray(rz,float)
    ij=np.arange(len(rz)*n).reshape(-1,n)
    a=np.arange(n)*2*np.pi/n
    v=np.stack(np.broadcast_arrays(rz[:,0,None]*np.cos(a),rz[:,0,None]*np.sin(a),rz[:,1,None]),-1).reshape(-1,3)
    b=np.roll(ij,-1,axis=1);c=np.roll(b,-1,axis=0);d=np.roll(ij,-1,axis=0)
    t=np.stack([ij,b,c,ij,c,d],axis=-1).reshape((-1,3))
    x,y=rz.T
    if x@np.roll(y,-1)-y@np.roll(x,-1)<0:t=t[:,::-1]
    if split:
        tri=t.reshape(len(rz),2*n,3)
        # Duplicate the common loops only at sharp contour edges.
        u=np.repeat(np.arange(len(rz)),2).reshape(-1,2)
        ind=np.column_stack([u[:,0],np.roll(u[:,1],-1)]).ravel()
        vec=np.stack([v.reshape(-1,n,3),np.roll(v.reshape(-1,n,3),-1,axis=0)],axis=1).reshape(-1,3)
        raw=tri//n
        idx=(np.where(raw==np.arange(len(rz))[:,None,None],0,1)+2*np.arange(len(rz))[:,None,None])*n+tri%n
        return vec,idx.reshape(-1,3)
    return v,t
def cells(out,put,sets):
    def part(n,label,side,col,v,t,aux=False):
        a=dict(name=n,label=label,group=side,kind='copper'if aux else('seal' if 'lip'in n else 'insulator'),paint=col,xyz=[[0,0,0]],aux=aux,art=False,localCell=True,
               k=1000.,v=put(np.rint(v*1000.).astype('<i2')),f=put(np.diff(t.ravel(),prepend=0).astype('<i4')),ao=None)
        out.append(a);return a
    n=64;unit=1.2725054
    ids=None;shape=None
    for j,name in enumerate(sets):
        src=root/'构建/FEM'/name;a=np.load(src/'field.npz')
        init=a['initial'];trace=a['trace'];adj=dict(trace);q=[int(trace[0,0])]
        while adj[q[-1]]!=q[0]:q.append(int(adj[q[-1]]))
        assert len(q)==len(trace)
        if ids is None:
            ids=q;shape=init[q]
            qv,f=sweep(shape,n)
            cell=part('cell_lip','空心密封凸台','plug','#138458',qv,f)
        else:assert ids==q and np.allclose(init[q],shape)
        field=a['coords'][:,q,:];disp=field-shape
        records=json.loads((src/'curve.json').read_text())
        stations=np.array([r['D_mm']for r in records])
        assert len(disp)==len(stations)
        assert np.max(abs(disp))<3.27
        data0=dict(sub=name,start=stations[0],end=stations[-1],n=len(records),d=stations.round(9).tolist(),pts=len(q),
             ix=put(np.repeat(np.arange(len(q),dtype='<u2'),n)),v=put(np.rint(disp*10000).astype('<i2')),
             force=[round(a['force_N'],7)for a in records],radius=[round(a['inner_radius_mm'],7)for a in records])
        cell['field'if j==0 else 'alternate']=data0
    a=B['socket_face'];b=a+B['land'];r=B['bore_d']/2;r1=B['entry_d']/2;d=B['cup_entry']
    shapes=[
      ('cell_face','灰色导入口','socket','#393f46',[(unit,-a),(r1,-a),(r1,-b),(r,-b-r1+r),(r,-d),(unit,-d)]),
      ('cell_insert','插座绝缘基座','socket','#4e565b',[(unit,-d),(.79,-d),(.79,-9.6),(unit,-9.6)]),
      ('cell_base','插头绝缘基座','plug','#788d83',[(.395,B['pin_support']),(unit,B['pin_support']),(unit,21.0),(.79,21.0),(.79,16.21),(.395,16.21)])]
    for tag,label,side,col,rz in shapes:
        v,t=sweep(rz,n,True)
        part(tag,label,side,col,v,t)
    for p in ('hood','sleeve','leaf'):
        m=np.load(root/'构建/mesh'/('S20_'+p+'.npz'))
        part('cell_'+p,{'hood':'金属插孔护筒','sleeve':'插孔压接体','leaf':'弹性接触簧片'}[p],'socket','#eeb24a',m['v'],m['f'],True)
def record(put):
    rows=[]
    for key in ('空孔','装孔'):
        a=np.genfromtxt(root/('验证/力学/整圈/'+key+'.csv'),names=True,delimiter=',')
        names=['t','D','setback','theta','compression','drive','wave','lip','seal','normal_seat','normal_cam','has_seated']
        t=np.column_stack([a[k]for k in names])
        first=np.zeros(len(names));first[1:5]=initial(Setup())
        arr=np.vstack([first,t])
        row=dict(name=key,fields=names,t=put(arr.astype('<f4')),n=len(arr),duration=t[-1,0],peak_moment_Nm=abs(a['drive']).max()/1000,
             first_impact=int(np.flatnonzero(a['normal_seat']>0)[0]+1))
        rows.append(row)
    traces=[]
    for tag in ('fwd','rev'):
        a=np.genfromtxt(root/('验证/力学/方向性/default_'+tag+'.csv'),names=True,delimiter=',')
        a=a[(a['time_s']>.17)&(a['time_s']<.62)]
        tr=np.column_stack([a['time_s'],a['effort_Nmm']/1000])
        traces.append(dict(v=put(tr.astype('<f4')),n=len(a)))
    return dict(cycles=rows,matched=traces)
