"""Contact sensitivity only. Trim the 16 outside corners of the eight TE lobes.
No change to the nominal STEP, motor model, inertia, camera or controller.
"""
from pathlib import Path
import numpy as np,json,sys,os,shutil,tempfile,argparse,math
import xml.etree.ElementTree as ET
import mujoco as mj
from scipy.spatial import ConvexHull
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here))
from 接口几何 import Model,read,sha,pack,ROT
from 抓持 import te
Z=Model('TE');S=Z.S;U=S['grip'];H=Z.half
def fillets(v,r):
    R=S['ring_out']
    # Chamfer vertices stay at their nominal stations. At each end of the
    # constant-radius cylinder, trim between the side and the adjacent chord.
    hold=np.ones(len(v),bool);arcs=[]
    for z in [U['full_diameter_from'],U['full_diameter_to']]:
        ids=np.where((abs(v[:,2]-z)<1.e-7)&(abs(np.linalg.norm(v[:,:2],axis=1)-R)<1.e-7))[0]
        ids=ids[np.argsort(np.unwrap(np.arctan2(v[ids,1],v[ids,0])))]
        assert len(ids)==43
        for first,other in [(ids[0],ids[1]),(ids[-1],ids[-2])]:
            x=v[first,:2];direction=np.arctan2(x[1],x[0]);alpha=round(direction/(math.pi/4))*math.pi/4
            e=-np.array([np.cos(alpha),np.sin(alpha)]);a=v[other,:2]-x
            length=np.linalg.norm(a);b=a/length
            angle=np.arccos(np.clip(e@b,-1.,1.))
            short=r/np.tan(angle*.5)
            assert short<length and short<(-x@e-U['cut_plane'])
            c=x+(r/np.sin(angle*.5))*(e+b)/np.linalg.norm(e+b)
            n=(x+short*e-c)/r;m=(x+short*b-c)/r
            # Samples on the arc, with endpoints exactly tangent to both planes.
            t=np.linspace(0.,1.,25)[:,None];norm=(1.-t)*n+t*m;norm/=np.linalg.norm(norm,axis=1)[:,None]
            pts=np.c_[c+r*norm,np.full(len(t),z)]
            assert np.max(np.linalg.norm(pts[:,:2],axis=1))<=R+1.e-7
            arcs.append(pts)
            hold[first]=False
    points=np.vstack([v[hold],*arcs]);new=ConvexHull(points)
    before=ConvexHull(v)
    worst=float(max(np.max(row[:3]@points.T+row[3])for row in before.equations))
    if worst>1.e-7:raise ValueError(('not a subset',worst))
    assert before.volume>new.volume
    return points[new.vertices],before.volume-new.volume,worst
def check_support(m,trial,tree=None):
    tree=tree or here/'验证'
    t=Path(trial).resolve()
    o=read(tree/'极值面'/(t.name+'.json'))
    event=next(u for u in o['rows']if u['index']==0)
    raw=t/'finish/trajectory.csv.poses'
    q=np.memmap(raw,dtype='<f8',mode='r').reshape(-1,m.nq+1)
    d=mj.MjData(m)
    d.qpos[:]=q[o['peak_index']-1,1:]
    mj.mj_fwdPosition(m,d)
    R=m.body('ring').id
    def xy(name):
        i=m.geom(name).id;a=m.geom_dataid[i];first=m.mesh_vertadr[a]
        v=m.mesh_vert[first:first+m.mesh_vertnum[a]].astype(float)
        return (v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]-d.xpos[R])@d.xmat[R].reshape(3,3)*ROT-[0.,0.,H]
    tests=[]
    for pair in event['pairs']:
        for g in pair['collision']:
            if abs(g['tangential'])<.95:continue
            v=np.array(g['point_mm'][:2])/g['radius_mm']
            n=np.r_[g['radial']*v+g['tangential']*np.array([-v[1],v[0]]),g['axial']]
            a=xy(pair['finger']);b=xy(pair['sleeve'])
            gap=float((a@n).min()-(b@n).max())
            contacts=[float(c.dist)for c in d.contact if {m.geom(int(j)).name for j in c.geom}=={pair['finger'],pair['sleeve']}]
            assert gap<=0. or not contacts
            tests.append(dict(finger=pair['finger'],sleeve=pair['sleeve'],axis_margin_um=1000.*gap,contact_gaps_mm=contacts))
    assert tests
    return tests
def create(src,dst,r_um,prior=None,tree=None):
    src=src.resolve();dst=dst.resolve()
    if dst.exists()or dst.is_relative_to(src):raise ValueError('choose a new destination')
    meta=read(src/'model_provenance.json')
    assert meta['target']=='TE'and 'edge_sensitivity'not in meta
    if not 0.<r_um<=200.:raise ValueError('diagnostic range is (0,200] µm')
    if shutil.disk_usage(dst.parent).free<309*2**30:raise RuntimeError('leave 300GiB')
    with tempfile.TemporaryDirectory(dir=dst.parent)as q:
        d=Path(q)/'src'
        shutil.copytree(src,d,ignore=shutil.ignore_patterns('bin','__pycache__','*.so','MUJOCO_LOG.TXT'))
        (d/'bin').mkdir()
        filename=d/'data/grasp.xml'
        assert sha(filename)==meta['diff']['data/grasp.xml']['output']
        x=ET.parse(filename);records=[]
        for k,P in enumerate(te(S)):
            if k<13 or k>27 or k%2==0:continue
            el=x.find(f'./asset/mesh[@name="m3_grip_{k}"]')
            a=np.fromstring(el.get('vertex'),sep=' ').reshape(-1,3)
            assert np.allclose(a*ROT-[0.,0.,H],P,atol=1.e-7,rtol=0)
            Q,vol,over=fillets(P,r_um*.001)
            el.set('vertex',pack((Q+[0.,0.,H])*ROT))
            records.append(dict(cell=k,volume_removed_mm3=float(vol),outside_parent_mm=over))
        assert len(records)==8
        x.write(filename,encoding='utf8',xml_declaration=False)
        m=mj.MjModel.from_xml_path(str(filename))
        assert m.ngeom==meta['solver']['ngeom']and m.nq==meta['solver']['nq']
        note=dict(reference_sha=meta['diff']['data/grasp.xml']['output'],cells=records,radius_um=r_um,
            scope='sensitivity of 16 exterior edges only. Same parent envelope, unchanged mass and cameras.',
            removed_mm3=sum(c['volume_removed_mm3']for c in records),surface_sha=sha(filename))
        if prior:note['replay_geometry']=check_support(m,prior,tree)
        meta['edge_sensitivity']=note
        meta['diff']['data/grasp.xml']['output']=sha(filename)
        for key,val in meta['diff'].items():
            if val['output']:assert sha(d/key)==val['output'],key
        (d/'model_provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
        d.rename(dst)
    print(dst.name,note['removed_mm3'],note.get('replay_geometry'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path);p.add_argument('dst',type=Path)
    p.add_argument('--um',type=float,required=True);p.add_argument('--frame',type=Path)
    p.add_argument('--evidence',type=Path,default=here/'验证')
    a=p.parse_args();create(a.src,a.dst,a.um,a.frame,a.evidence)
