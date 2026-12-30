"""Run the actual MuJoCo guide, key and plate collision shapes; keep both clashes and clear states."""
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np,os,sys,json,mujoco as mj,xml.etree.ElementTree as ET,copy
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from 接口几何 import Model,read
def check(xml,k,dest=None):
    Z=Model(k);S=Z.S;m=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(m);ix=m.joint('payload').qposadr[0]
    i=m.body('socket').mocapid[0];d.mocap_pos[i]=[0.,0.,1200.];d.mocap_quat[i]=[1.,0.,0.,0.]
    data=[]
    def test(D,ang,u):
        d.qpos[ix:ix+3]=[u,0.,1200.-D];a=np.deg2rad(ang)*.5;d.qpos[ix+3:ix+7]=[np.cos(a),0.,0.,np.sin(a)]
        mj.mj_fwdPosition(m,d)
        pair=[]
        for c in d.contact:
            ids=[m.geom(n).name for n in c.geom]
            if any(z.startswith('wall')for z in ids):
                pair.append({'geom':ids,'gap':float(c.dist)})
        return min((p['gap']for p in pair),default=0.)
    for depth,angle,off,should in [(4.1,0.,0.,False),(4.1,.4,0.,False),(4.1,.46,0.,True),(4.1,-1.,0.,True),
       (4.1,3.,0.,True),(4.1,72.,0.,True),(6.,0.,0.,False),(7.85,0.,0.,False),(13.62,0.,0.,False),(15.0114,0.,0.,False),
       (4.1,0.,.11,False),(4.1,0.,.15,True),(14.6,.46,0.,True)]:
        g=test(depth,angle,off);data.append(dict(D=depth,degrees=angle,x=off,expect_overlap=should,mj_min_mm=g,ok=bool((g< -1.e-6)==should)))
    ylo,yhi=0.,1.
    for _ in range(21):
        mid=(ylo+yhi)/2.
        if test(4.1,mid,0.)< -1.e-7:yhi=mid
        else:ylo=mid
    # A separate spherical pin checks that all four slotted mounting holes
    # are open all the way through the imported contact asset.
    shape=ET.parse(xml);sub=ET.Element('mujoco');asset=ET.SubElement(sub,'asset');world=ET.SubElement(sub,'worldbody')
    keys=[]
    for g in shape.findall('./worldbody/body[@name="socket"]/geom'):
        if not g.attrib['name'].startswith('guard_plate_'):continue
        a=shape.find("./asset/mesh[@name='"+g.get('mesh')+"']")
        asset.append(copy.deepcopy(a));world.append(copy.deepcopy(g));keys.append(g.get('mesh'))
    probe=ET.SubElement(world,'body');ET.SubElement(probe,'freejoint')
    ET.SubElement(probe,'geom',dict(name='test',type='sphere',size='1.5',mass='.1',contype='2',conaffinity='0'))
    plate=mj.MjModel.from_xml_string(ET.tostring(sub,encoding='unicode'));q=mj.MjData(plate)
    p=sum(S['flange_hole_pitch'])/4.;z0=-S['flange_end'];z1=z0+S['flange_thickness'];holes=[]
    def touch(x,y,z):
        q.qpos[:3]=[x,y,z];mj.mj_fwdPosition(plate,q)
        return min([c.dist for c in q.contact]+[0.])
    for i in (-1,1):
        for j in (-1,1):
            a=min(touch(i*p,j*p,z)for z in np.linspace(z0-2.,z1+2.,65))
            holes.append(dict(x=i*p,y=j*p,free=a==0.))
    for a,b in [(z1,1),(z0,-1)]:
        assert touch(21.2,0,a+b*1.52)==0.
        assert abs(touch(21.2,0,a+b*1.48)+.02)<.0001
    r=dict(model=k,source_nq=m.nq,colliders=m.ngeom,flange_cells=len(keys),holes=holes,plate_z_mm=[z0,z1],
       test_radius_mm=1.5,axial_levels=65,nominal_positive_yaw_contact_deg=yhi,poses=data)
    folder=dest or base/'验证';folder.mkdir(exist_ok=True,parents=True)
    file=folder/('导向_'+k+'_'+str(m.nq)+'.json')
    file.write_text(json.dumps(r,indent=2))
    print(k,m.nq,m.ngeom,len(keys),yhi,[d for d in data if not d['ok']],flush=True)
    assert all(e['free']for e in holes)and all(e['ok']for e in data)
if __name__=='__main__':
    Z=Path(sys.argv[1])
    if Z.is_dir():check(Z/'data/grasp.xml',read(Z/'model_provenance.json')['target'],Path(sys.argv[2])if len(sys.argv)>2 else None)
    else:check(Z,sys.argv[2])
