"""Re-register the original robot-side mount on the actual terminal
flange. Do not move the hand. Only locally owned hardware is exported."""
from pathlib import Path
import json,numpy as np,hashlib,sys,os,xml.etree.ElementTree as et,base64,gzip
from 硬件 import sha,read,script
def digest(x):return hashlib.sha256(x).hexdigest()
def cut(tri,z):
    # Plane clipping, preserving the original triangle order.
    x=tri[:,:,2];below=tri[x.max(1)<=z]
    mid=tri[(x.min(1)<z)&(x.max(1)>z)]
    faces=[]
    for f in mid:
        a=[]
        for p,q in zip(f,f[[1,2,0]]):
            if p[2]<=z:a.append(p)
            if (p[2]<z and q[2]>z) or (q[2]<z and p[2]>z):
                a.append(p+(q-p)*((z-p[2])/(q[2]-p[2])))
        for j in range(2,len(a)):faces.append([a[0],a[j-1],a[j]])
    return np.concatenate([below,np.array(faces)])
def profile(low,radius):
    # The most constraining point lies on an edge of a triangle cut
    # by a coaxial cylinder, or at an interior stationary point. Use
    # the min radius of the complete section below each profile knot.
    v=cut(low,radius)
    x=v[:,:,[0,1]].reshape(-1,2);y=v[:,[1,2,0],:2].reshape(-1,2)
    d=y-x
    t=(-np.sum(x*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1.e-19)).clip(0,1)
    return float(np.linalg.norm(x+t[:,None]*d,axis=1).min())
def lathe(prof,N=288):
    # Reverse for outward faces in the (r,z) plane.
    a=np.arange(N)*(2*np.pi/N)
    p=np.array([np.stack([r*np.cos(a),r*np.sin(a),np.full(N,z)],axis=1)for r,z in prof])
    b=np.roll(p,-1,axis=0);c=np.roll(b,-1,axis=1);d=np.roll(p,-1,axis=1)
    return np.stack([p,d,c,p,c,b],2).reshape(-1,3,3)
def shoes(mesh,base,end):
    # The arm side of the quick-change fitting was not supplied with the
    # tool. Register three inferred pads against the actual sloping faces.
    a=cut(mesh,end)
    N=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);area=.5*np.linalg.norm(N,axis=1)
    faces=a[(N[:,2]<-1.60*area)&(area>1.e-5)]
    centre=faces.mean(1);angle=np.arctan2(centre[:,1],centre[:,0])
    sector=np.rint((angle-np.pi/2)/(2*np.pi/3)).astype(int)%3
    patches=[]
    for tag in range(3):
        row=faces[sector==tag]
        cross=np.cross(row[:,1]-row[:,0],row[:,2]-row[:,0])
        patches.append(dict(azimuth_deg=(90+120*tag)%360,triangles=len(row),
                  projected_area_mm2=float(-cross[:,2].sum()/2),face_area_mm2=float(np.linalg.norm(cross,axis=1).sum()/2)))
    assert all(r['projected_area_mm2']>700 for r in patches)
    # Only boundary edges need vertical walls. Nominal faces are exactly
    # coincident, with opposite normals; no sleeve is extended into the palm.
    edges={}
    for tri in faces:
        for a,b in zip(tri,tri[[1,2,0]]):
            k=tuple(sorted((tuple(a.round(6)),tuple(b.round(6)))))
            if k in edges:del edges[k]
            else:edges[k]=(a,b)
    X=[]
    for a,b in edges.values():
        u=a.copy();v=b.copy();u[2]=v[2]=base
        X.extend([[a,b,v],[a,v,u]])
    return np.concatenate([faces[:,[2,1,0]],np.array(X)]),patches
def hardware(L,output,stamp=None,source=None):
    base=L/'辨识/控制器/data'
    # Only the pre-K robot mounting shell. Exclude all original fingers,
    # L and J connector parts, and the obsolete tool-side hand.
    candidates=[L.parent/'J双环境_指根全桥与腕力装配/J/data/surfaces.npz',L.parent/'kcgtest1_baseline4/assembly/data/surfaces.npz',L.parent/'基线4_TE_M2_7680八例/assembly/data/surfaces.npz']
    src=Path(source)if source else next((p for p in candidates if p.exists()),None)
    if not src:raise FileNotFoundError('Original robot adapter source missing. Supply the J hand surface file with --mount-source.')
    with np.load(src,allow_pickle=False)as data:
        w=data['finger_handbase_link_v'];F=data['finger_handbase_link_f']
        assert w.shape[1]==3 and F.shape[1]==3
        tri=w[F];tri=tri[tri[:,:,2].min(1)<83]
    with np.load(base/'surfaces.npz',allow_pickle=False)as data:
        v=data['finger_handbase_link_v'];f=data['finger_handbase_link_f']
        low=v[f];low=low[low[:,:,2].min(1)<78.]
    wrist=read(base/'parameters.json')['flange_from_hand']
    rel=np.array(wrist);assert np.allclose(rel[:3,:3],np.eye(3),atol=1.e-12)
    coord=rel[2,3]*1000.
    for source_xml in ('grasp.xml','arm_g.xml','observer.xml'):
        root=et.parse(base/source_xml)
        palm=root.find('.//body[@name="iiwa_link_7"]/body[@name="frozen_hand"]')
        assert palm is not None and palm.find('joint')is None
        assert np.allclose(np.fromstring(palm.get('pos'),sep=' '),[0.,0.,coord],atol=1.e-9)
        assert np.allclose(np.fromstring(palm.get('quat'),sep=' '),[1,0,0,0],atol=1.e-9)
    assert abs(coord-45.)<1.e-8 and 68.42<v[:,2].min()<68.43
    # The register lip (ID 64 mm) surrounds, rather than bears against,
    # the original metal surface. Recover the broad planar flange at +3.
    z=tri[:,:,2]
    flat=np.ptp(z,1)<.0001
    planar=tri[flat]
    def face(value):
        a=planar[np.abs(np.mean(planar[:,:,2],1)-value)<.0005]
        area=.5*np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)
        assert area.sum()>500
        return float(np.average(a[:,:,2].mean(1),weights=area)),float(area.sum())
    seat,contact=face(3.);shoulder,_=face(62.);ceiling,_=face(77.5)
    w=tri.copy();w[np.abs(z-shoulder)<.0002,2]=shoulder
    body=cut(w,shoulder);body[:,:,2]-=seat
    # Restore the source nominal 63 mm pilot as a circumscribed mesh.
    # The inscribed 24-sided export intrudes into the circular flange by
    # about 0.27 mm. Keep the 0.5 mm chamfer and 67 mm outside diameter.
    neck=body[body[:,:,2].min(1)<-.001]
    rr=np.linalg.norm(neck[:,:,:2],axis=-1)
    assert np.allclose(np.unique(rr.round(3)),[31.5,32.,33.5],atol=1.e-4)
    body=body[body[:,:,2].min(1)>=-.001]
    body[:,:,2][np.abs(body[:,:,2])<.0001]=0.
    lip_id=31.501/np.cos(np.pi/576)
    register=lathe([(lip_id,0.),(lip_id,-2.5),(32.,-3.),(33.5,-3.),(33.5,0.)],576)
    g=body.mean(1)
    shell=body[(g[:,2]<42.999)&(g[:,0]<49.)]
    flange=body[g[:,2]>=42.999]
    terminal=body[(g[:,2]<42.999)&(g[:,0]>=49.)]
    end=ceiling-seat;start=shoulder-seat;top=float(v[:,2].min())
    outer=77.5;inner=40.
    assert top>start and end>top
    # The relieved band underneath the tool stays inside the minimum
    # tool radius in the entire overlap, including triangle interiors.
    cut_r=profile(low,end)-.01
    prof=[(inner,start),(outer,start),(outer,top),(cut_r,top),(cut_r,end),(inner,end)]
    plate=lathe(prof)
    pads,patches=shoes(low,top,end)
    land=np.concatenate([plate,pads])
    # Original display is quantized to 16 bits per axis. The mounting
    # seats need the exact physical contact vertices, so restore just these
    # coordinates after the original hand mesh has been decoded. No face,
    # transform, or dimension from the actual hand is moved.
    old=L/'输出/回放数据/硬件.js'
    view=json.loads(old.read_text().split('=',1)[1].strip().rstrip(';'))
    buf=gzip.decompress(base64.b64decode(view['geom']))
    desc=view['shapes'][8]
    assert desc['name']=='handbase_link' and desc['tri']==len(f)
    inds=np.frombuffer(buf,dtype='<u4'if desc['n']>=65536 else'<u2',offset=desc['fo'],count=3*len(f)).reshape(-1,3)
    positions=np.frombuffer(buf,dtype='<u2',offset=desc['vo'],count=3*desc['n']).reshape(-1,3)
    select=(v[f][:,:,2].min(1)<end+.01)
    ix=inds[select].ravel();q=v[f[select]].reshape(-1,3)
    a,j=np.unique(ix,return_index=True);coords=q[j]
    assert np.max(np.abs(q-coords[np.searchsorted(a,ix)]))<1.e-5
    diff=positions[a]*np.array(desc['ds'])+np.array(desc['lo'])-coords
    assert np.max(np.abs(diff))<.002
    precise=np.c_[a,coords].astype('<f4')
    correction=base64.b64encode(precise.tobytes()).decode()
    # All mm coordinates are relative to the wrist. Group colours aid
    # inspection. Original L camera and its optical transform stay fixed.
    groups={'housing':np.concatenate([shell,register]),'plate':flange,'side':terminal,'coupler':land}
    assert sum(len(a) for a in [shell,flange,terminal])==len(body)
    report=dict(arm_plane_mm=coord,body_datum_mm=seat,datum_area_mm2=contact,original_gap_mm=top,relative_dofs=0,
       hand_start_mm=top,shell_end_mm=start,engagement_end_mm=end,mating_profile_mm=prof,pad_contacts=patches,pilot_id_mm=63.,pilot_export_radius_mm=lip_id,
       restored_vertices=len(precise),display_quantization_mm=np.max(abs(diff),axis=0).tolist(),
       precision_sha=digest(precise.tobytes()),source_sha=sha(src),hand_sha=sha(base/'surfaces.npz'),builder=sha(Path(__file__)),
       scope='Registration from the parent robot assembly. Mating relief derived from the KCG hand. Fixed-frame display and clearance check only.')
    raw=bytearray();layers=[]
    for name,a in groups.items():
        mask=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)>1.e-9
        a=np.ascontiguousarray(a[mask],dtype='<f4')
        layers.append(dict(name=name,offset=len(raw),triangles=len(a)))
        raw+=a.tobytes()
    report['mesh']=digest(raw);report['layers']=layers
    output.mkdir(parents=True,exist_ok=True)
    dest=output/'腕座.js'
    script(dest,'J35_WRIST',dict(layers=layers,seat=correction,geom=base64.b64encode(gzip.compress(raw,compresslevel=4,mtime=0)).decode(),joint_mm=coord))
    report['display']=sha(dest)
    if stamp:stamp.write_text(json.dumps(report,indent=1,ensure_ascii=False)+'\n')
    print('mount',len(body),prof[:4],prof[-2:],seat,top,round(len(raw)/1e6,2))
    return report
if __name__=='__main__':
    hardware(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
