"""Inscribed outer pilot and keys, tangent supports on the inside of the bore.
The collision solid occupies only the material side of the ideal guide surfaces.
Check the compiled MuJoCo vertices, not just the double precision input.
"""
import os,sys,math,numpy as np,mujoco as mj,xml.etree.ElementTree as ET
import shutil,json,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from 接口几何 import Model,sha,read,pack
from 导向 import audit
from 抓持 import rotate,barrel
pi=math.pi
# Floating point allowance on the order of a few float32 ULPs. Geometry
# is compiled to single precision vertices, then transformed back for audit.
# Wall, lug and barrel have different extents in the local mesh frame.
# Use one float32 relative resolution at their half spans. Certify every
# resulting vertex after actual compilation, including the plane offsets.
eps=float(np.finfo('f4').eps)
margin=eps*7.
lug_margin=eps*4.
pilot_margin=eps*22.
def direction(a):return np.array([np.cos(a),np.sin(a)])
def tangent(a):return np.array([-np.sin(a),np.cos(a)])
def wall(S,n):
    mat=[];proof=[]
    r0=S['Rsocket'];r1=S['Rslot'];c=S['entry_chamfer']
    angles=np.radians([*S['N_angles_deg'],360.])+pi/2
    widths=np.r_[S['slot_widths'],S['slot_widths'][0]]*.5+margin
    zlow=-13.843+margin;top=-margin
    for groove in (False,True):
        for j in range(5):
            a,b=angles[j:j+2];wa,wb=widths[j:j+2]
            if groove:
                base=r1;face=base;u0,u1=a,a;d0,d1=-wa,wa
            else:
                base=r0;face=base+c;u0,u1=a,b;d0,d1=wa,-wb
            L=u0+math.asin(d0/face);H=u1+math.asin(d1/face)
            count=max(3,math.ceil((H-L)*n/(2*pi)))
            grid=np.linspace(L,H,count+1);mid=(grid[1:]+grid[:-1])*.5
            step=(H-L)/count
            def line(r,z):
                # Intersect consecutive tangent planes. At a slot, intersect
                # the last tangent with the actual constant-width key plane.
                v=np.c_[np.cos(grid),np.sin(grid)]*((r+margin)/math.cos(step*.5))
                v[0]=np.linalg.solve([direction(mid[0]),tangent(u0)],[r+margin,d0])
                v[-1]=np.linalg.solve([direction(mid[-1]),tangent(u1)],[r+margin,d1])
                return np.column_stack((v,np.full(len(grid),z)))
            layers=[line(base,zlow),line(base,top if groove else -c)]
            if not groove:layers.append(line(face,top))
            outer=19.5707-margin
            def boundary(z):
                x=grid.copy();x[0]=u0+math.asin(d0/outer);x[-1]=u1+math.asin(d1/outer)
                # Near the outer corners the change of polar angle can exceed
                # the central step. Distribute it over this one angular section.
                if np.min(np.diff(x))<=0:x=np.linspace(x[0],x[-1],len(grid))
                return np.c_[outer*np.cos(x),outer*np.sin(x),np.full(len(x),z)]
            layers.extend([boundary(zlow),boundary(top)])
            for k,g in enumerate(mid):
                v=np.vstack([q[k:k+2]for q in layers]);mat.append(v)
                proof.append((g,base,groove,a,b,j))
    return mat,proof
def key(j,S,n):
    angle=(90.+S['N_angles_deg'][j])*pi/180.
    r=S['Roverkey']-lug_margin;root_r=S['Rguide']-.12+lug_margin
    w=.5*S['key_widths'][j]-lug_margin;z0=S['key_front']+lug_margin;z1=S['key_rear']-lug_margin
    arc=math.asin(w/r);phase=np.linspace(-arc,arc,n+1)
    p=np.vstack([np.c_[r*np.cos(phase),r*np.sin(phase)],[[root_r,w],[root_r,-w]]])
    v=rotate(np.vstack([np.c_[p,np.full(len(p),z)]for z in [z0,z1]]),angle)
    k=np.arange(len(p))
    e=np.vstack([np.c_[k,(k+1)%len(p)]+len(p)*i for i in (0,1)]+[np.c_[k,k+len(p)]])
    b=np.r_[tangent(angle),0.]
    planes=np.c_[np.vstack([b,-b]),np.full(2,-S['slot_widths'][j]/2)]
    return (len(v),len(e),v,planes,e)
def compiled(m,k):
    g=m.geom(k);i=g.dataid[0];j=m.mesh_vertadr[i]
    mat=np.zeros(9);mj.mju_quat2Mat(mat,g.quat)
    return m.mesh_vert[j:j+m.mesh_vertnum[i]].astype(float)@mat.reshape(3,3).T+g.pos
def certify(m,S,cells,proof,pilot_end,div):
    radial=[];flanks=[];front=[];outer=[];gap=[];under=[]
    norms=[];nall=0
    for idx,(v,(g,base,groove,a,b,j))in enumerate(zip(cells,proof)):
        u=compiled(m,'wall'+str(idx));nall+=len(u)
        xy=u[:,:2];r=np.linalg.norm(xy,axis=1);normal=direction(g)
        z=u[:,2];floor=base+(0 if groove else np.maximum(z+S['entry_chamfer'],0.))
        radial.append(float(min(xy@normal-floor)))
        if not groove:
            flanks.extend([float(min(xy@tangent(a))-.5*S['slot_widths'][j]),
                   float(min(-xy@tangent(b))-.5*S['slot_widths'][(j+1)%5])])
        front.extend([-max(z),min(z)+13.843])
        outer.append(19.5707-max(r))
        inner=np.where(r<19.4)[0]
        assert len(inner)>0 and len(inner)==len(v)-4
        gap.append(float(max(r[inner]-(np.asarray(floor)+np.zeros_like(r))[inner])))
    pts=compiled(m,'pilot')
    front.extend([min(pts[:,2]),pilot_end-max(pts[:,2])])
    def profile(p,angle,R):
        e=R-np.linalg.norm(p[:,:2],axis=1)
        under.append(min(e));norms.append(float(max(e)+R*(1-math.cos(angle))))
    profile(pts,math.pi/(256*div),S['Rguide'])
    for i,j in enumerate([3,2,1,0,4]):
        g=compiled(m,'key'+str(i));w=.5*S['key_widths'][j];angle=math.radians(90.+S['N_angles_deg'][j])
        flanks.append(w-max(abs(g[:,:2]@tangent(angle))))
        under.append(min(g[:,:2]@direction(angle))-(S['Rguide']-.12))
        front.extend([min(g[:,2])-S['key_front'],S['key_rear']-max(g[:,2])])
        high=np.linalg.norm(g[:,:2],axis=1)>S['Roverkey']-.01
        assert high.sum()==2*(5*div+1)
        profile(g[high],math.asin(w/S['Roverkey'])/(5*div),S['Roverkey'])
    stats=dict(min_compiled_bore_slack_mm=min(radial),min_side_slack_mm=min(flanks),
           min_front_slack_mm=min(front),min_outer_slack_mm=min(outer),min_pilot_key_slack_mm=min(under))
    vals={k:float(v)for k,v in stats.items()}
    assert min(vals.values())>=-1.e-10,vals
    return dict(**vals,wall_inner_vertex_bound_mm=max(gap),pilot_sag_bound_mm=norms[0],
        key_sag_bound_mm=max(norms[1:]),wall_vertex_count=nall,wall_cells=len(cells),pilot_length_mm=pilot_end,
        pilot_vertices=len(pts),key_arc_segments=5*div,wall_allowance_mm=margin,lug_allowance_mm=lug_margin,pilot_radius_allowance_mm=pilot_margin)
def build(source,dest,div=4):
    src=source.resolve(strict=True);target=dest.resolve()
    if target.exists() or target.is_relative_to(src):raise ValueError('use a new destination')
    if div not in (1,2,3,4,5):raise ValueError('guide resolution')
    target.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(target.parent).free<306*2**30:raise RuntimeError('maintain disk reserve')
    meta=read(src/'model_provenance.json');z=Model.from_build(meta);S=z.S
    assert 'guide_envelope' not in meta
    shutil.copytree(src,target,ignore=shutil.ignore_patterns('*.pyc','*.so','__pycache__','MUJOCO_LOG.TXT','*.log'))
    f=target/'data/grasp.xml';xml=ET.parse(f);asset=xml.find('./asset');body=xml.find('.//body[@name="socket"]')
    old=[a for a in body.findall('geom')if a.get('name','').startswith('wall')]
    assert meta['guide_and_flange']['wall_cells']==len(old)
    start=list(asset).index(asset.find('./mesh[@name="'+old[0].get('mesh')+'"]'));at=list(body).index(old[0])
    for g in old:
        asset.remove(asset.find('./mesh[@name="'+g.get('mesh')+'"]'));body.remove(g)
    cells,proof=wall(S,232*div)
    for j,v in enumerate(cells):
        name='b'+str(j)
        assert asset.find('./mesh[@name="'+name+'"]')is None
        center=(v.max(0)+v.min(0))*.5
        asset.insert(start+j,ET.Element('mesh',dict(name=name,vertex=pack(v-center))))
        body.insert(at+j,ET.Element('geom',{**old[0].attrib,'name':'wall'+str(j),'mesh':name,'pos':pack(center)}))
    pilot_end=7.6454 if z.te else S['band_range'][0]-.02
    pilot=barrel([(margin,S['Rguide']-pilot_margin),(pilot_end-margin,S['Rguide']-pilot_margin)],256*div)
    asset.find('./mesh[@name="outer"]').set('vertex',pack(pilot))
    keys=[]
    for i,j in enumerate([3,2,1,0,4]):
        obj=xml.find('.//geom[@name="key'+str(i)+'"]');v=key(j,S,5*div);keys.append(v)
        center=(v[2].max(0)+v[2].min(0))*.5
        obj.set('pos',pack(center))
        asset.find('./mesh[@name="'+obj.get('mesh')+'"]').set('vertex',pack(v[2]-center))
    xml.write(f,encoding='utf-8',xml_declaration=False)
    # Keep independent diagnostics at exactly the same key resolution.
    audit(target,keys,S);nv,ne=keys[0][:2]
    geom=target/'physics/geometry_data.hpp';t=geom.read_text()
    assert t.count('v[16][3]')==1 and t.count('edge[60][2]')==1
    geom.write_text(t.replace('v[16][3]',f'v[{nv}][3]').replace('edge[60][2]',f'edge[{ne}][2]'))
    file=target/'physics/audit.hpp';t=file.read_text();assert t.count('p[16][3]')==1
    file.write_text(t.replace('p[16][3]',f'p[{nv}][3]'))
    data=target/'data/surfaces.npz'
    with np.load(data,allow_pickle=False)as D:v={n:D[n]for n in D.files}
    v['keys']=np.vstack([a[2]for a in keys]);np.savez_compressed(data,**v)
    m=mj.MjModel.from_xml_path(str(f));base=mj.MjModel.from_xml_path(str(src/'data/grasp.xml'))
    assert m.ngeom-base.ngeom==len(cells)-len(old)
    for k in ('body_mass','body_inertia','body_pos','dof_armature','dof_damping','jnt_range','actuator_gainprm','actuator_biasprm'):
        assert np.array_equal(getattr(base,k),getattr(m,k)),k
    stat=certify(m,S,cells,proof,pilot_end,div)
    for i in range(base.ngeom):
        g=base.geom(i)
        if g.name.startswith('wall'):continue
        h=m.geom(g.name)
        assert np.array_equal(g.friction,h.friction)
        if g.name.startswith('key')or g.name=='pilot':continue
        for k in ('size','pos','quat'):assert np.array_equal(getattr(g,k),getattr(h,k)),(g.name,k)
    # The optional broad-phase validator checks this build's exact mesh sizes.
    empty=target/'physics/empty.hpp';text=empty.read_text()
    a=f'model->ngeom != {base.ngeom} || model->nmesh != {base.nmesh}'
    b=f'model->ngeom != {m.ngeom} || model->nmesh != {m.nmesh}'
    assert text.count(a)==1 and m.ngeom==m.nmesh+1 and 'geometry_indices'in meta
    empty.write_text(text.replace(a,b))
    for path in (f,data,geom,file,empty):
        name=str(path.relative_to(target));meta['diff'].setdefault(name,dict(source=sha(src/name)))['output']=sha(path)
    meta['guide_envelope']=dict(**stat,div=div,reference=sha(src/'model_provenance.json'),source=sha(Path(__file__)))
    meta['guide_and_flange'].update(wall_cells=len(cells),guide_max_chord_mm=stat['wall_inner_vertex_bound_mm'],
          pilot_chord_mm=stat['pilot_sag_bound_mm'],max_lug_chord_mm=stat['key_sag_bound_mm'])
    meta['solver'].update(ngeom=m.ngeom,nmesh=m.nmesh)
    (target/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False))
    print(meta['target'],stat,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('source',type=Path);a.add_argument('dest',type=Path);a.add_argument('--div',type=int,default=4)
    args=a.parse_args();build(args.source,args.dest,args.div)
