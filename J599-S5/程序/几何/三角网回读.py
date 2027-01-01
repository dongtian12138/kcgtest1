"""逐节点核对 GLB 二进制与闭合三角形。体积比较分剖分误差与序列化误差两层。"""
from 通用 import *
from 质量 import pack,describe
import struct,trimesh,numpy as np
def glbread(f):
    s=f.read_bytes()
    magic,v,size,n,js=struct.unpack_from('<4s4I',s)
    assert magic==b'glTF' and v==2 and size==len(s) and js==0x4E4F534A
    g=json.loads(s[20:20+n])
    nb,typ=struct.unpack_from('<II',s,20+n)
    binary=memoryview(s)[28+n:]
    assert typ==0x004E4942 and len(binary)==nb==g['buffers'][0]['byteLength'] and len(g['buffers'])==1
    assert 'uri'not in g['buffers'][0]
    def readaccess(i):
        a=g['accessors'][i]
        b=g['bufferViews'][a['bufferView']]
        dtype={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']]
        dim={'SCALAR':1,'VEC3':3}[a['type']]
        offset=b.get('byteOffset',0)+a.get('byteOffset',0)
        assert b['buffer']==0 and 'byteStride' not in b
        x=np.frombuffer(binary,dtype=dtype,count=a['count']*dim,offset=offset).reshape(-1,dim)
        assert np.isfinite(x).all()
        if 'min'in a:
            assert np.allclose(x.min(0),a['min']) and np.allclose(x.max(0),a['max'])
        return x
    return g,readaccess
def triangle_volume(v,f):
    tri=v[f].astype(float)
    return np.einsum('ij,ij->',tri[:,0,:],np.cross(tri[:,1,:],tri[:,2,:]))/6.
def meshcheck(p,g,reader,mesh_id):
    key=p['name']
    block=g['meshes'][mesh_id]
    assert block['name']==key and len(block['primitives'])==1
    pr=block['primitives'][0]
    v=reader(pr['attributes']['POSITION'])
    normals=reader(pr['attributes']['NORMAL'])
    f=reader(pr['indices']).reshape(-1,3)
    assert pr['mode']==4 and 0<=f.min()<=f.max()<len(v)
    assert np.max(np.abs(np.linalg.norm(normals,axis=1)-1.))<2.e-6
    mat=g['materials'][pr['material']]
    assert mat['name'].split(' · ')[0]==p['material']
    mm=v.astype(np.float64)*1000.
    model=trimesh.Trimesh(mm,f,process=True)
    assert model.is_watertight and model.is_winding_consistent and model.volume>0,(key,model.euler_number)
    assert model.body_count==p['count'],(key,model.body_count,p['count'])
    file=meshdir/(key+'.npz')
    with np.load(file,allow_pickle=False)as src:
        v0=src['v'].astype(float)
        t0=src['f']
    area=np.linalg.norm(np.cross(v0[t0[:,1]]-v0[t0[:,0]],v0[t0[:,2]]-v0[t0[:,0]]),axis=1)
    active=t0[area>1.e-15]
    used,inv=np.unique(active,return_inverse=True)
    assert np.array_equal(inv.reshape(-1,3),f)
    assert np.array_equal((.001*v0[used]).astype('<f4'),v)
    dv=np.linalg.norm(v0[used]-mm,axis=1).max()
    ref=triangle_volume(v0,t0)
    gvol=float(model.volume)
    vol0=p['volume']
    r=dict(part=key,group=p['group'],solids_per_instance=p['count'],instances=len(p['xyz']),
        triangles_per_instance=len(f),source_vertices=len(used),closed=True,oriented=True,
        vertex_delta_max_mm=dv,step_unit_mm3=vol0,triangulated_unit_mm3=ref,glb_unit_mm3=gvol,
        mesh_to_glb_relative=gvol/ref-1.,cad_to_glb_relative=gvol/vol0-1.)
    return r,model.center_mass,model.moment_inertia
def check(code):
    path=root/'总装'/(labels[code]+'.glb')
    sf=root/'总装'/(labels[code]+'.step')
    g,reader=glbread(path)
    n=g['nodes']
    assert g['scenes'][g['scene']]['nodes']==[0]and n[0]['children']==[1,2]
    assert n[2]['translation']==[0.,0.,.018] and n[2]['children']==[3,4]
    assert np.allclose(n[0]['rotation'],[0.,-2**(-.5),0.,2**(-.5)])
    assert n[0]['translation']==[.00875,0.,0.]
    assert n[3]['name']=='Body' and n[4]['name']=='Sleeve'
    assert n[0]['extras']['metalPinCount']==(128 if code=='C'else 0)
    assert n[0]['extras']['socketContacts']==(0 if code=='A'else 128)
    assert all('scale' not in q and 'matrix' not in q for q in n)
    assigned={k:j for j in (1,3,4)for k in n[j]['children']}
    assert len(assigned)==len(n)-5
    parents={'socket':1,'plug':3,'ring':4}
    db={p['name']:p for p in family()if code in p['mask']}
    assert len(db)==len(g['meshes'])
    ranks={k:0 for k in db}
    shapes={}
    for i,q in enumerate(n[5:],5):
        e=q['extras']
        key=e['geometry']
        p=db[key]
        assert p['label']==e['label'] and not e['decoration']
        assert p['group']==e['group'] and p['material']==e['material']
        assert assigned[i]==parents[p['group']] and p['count']==e['count']
        assert np.linalg.norm(np.array(q['translation'])*1000.-p['xyz'][ranks[key]])<1.e-8
        ranks[key]+=1
        if key in shapes:
            assert shapes[key]==q['mesh']
        else:shapes[key]=q['mesh']
    assert all(ranks[k]==len(db[k]['xyz']) for k in db)
    assert db['P26_rear_collar']['group']=='ring' and db['P26_rear_collar']['material']=='polymer'
    assert db['P26_snap_ring']['group']==db['P26_rear_stop']['group']=='plug'
    groups={k:[]for k in parents}
    seal=read(report/'装针静态复核.json')
    rows=[]
    for k,p in db.items():
        row,c,I=meshcheck(p,g,reader,shapes[k])
        rows.append(row)
        rho=M[p['material']+'_density_g_cm3']*.001
        if k in ('P26_lip_full','P26_seal_support_full'):
            rho*=seal['free_seal_volume_mm3']/seal['installed_seal_volume_mm3']
        if rho:
            for xyz in p['xyz']:
                groups[p['group']].append((rho*row['glb_unit_mm3'],c+np.asarray(xyz),rho*I))
    savecsv(report/(code+'_分件体积.csv'),rows)
    sums=lambda key:sum(r[key]*r['instances']for r in rows)
    solids=sums('solids_per_instance')
    ntri=sums('triangles_per_instance')
    vref,vm,vg=[sums(k)for k in ('step_unit_mm3','triangulated_unit_mm3','glb_unit_mm3')]
    assert solids=={'A':441,'B':953,'C':1081}[code]
    assert abs(vg/vm-1.)<1.e-6
    mr={}
    cad_mass=read(data/'mass.json')['cad']
    keys={'plug':'plug_full' if code=='C'else 'plug','socket':'socket'if code=='A'else'socket_with_optional_metal','ring':'ring'}
    for tag,parts in groups.items():
        actual=describe(pack(parts)); expected=cad_mass[keys[tag]]
        J=np.array(expected['I_com_kg_mm2'])
        mr[tag]=dict(cad_g=expected['mass_g'],glb_g=actual['mass_g'],relative_mass=actual['mass_g']/expected['mass_g']-1.,
            com_error_mm=np.linalg.norm(np.array(actual['com_mm'])-expected['com_mm']),
            tensor_relative=np.linalg.norm(J-actual['I_com_kg_mm2'])/np.linalg.norm(J),
            glb_jzz_kg_mm2=actual['I_com_kg_mm2'][2][2])
    dump(report/(code+'_显示网格质量.json'),mr)
    step=read(report/'总图回读.json')[labels[code]]
    assert step['sha256']==sha(sf) and step['solids']==solids and abs(step['volume_mm3']/vref-1)<1.e-6
    result=dict(case=code,version=spec['version'],step=str(sf.relative_to(root)),glb=str(path.relative_to(root)),
        step_sha=step['sha256'],glb_sha=sha(path),step_volume_mm3=step['volume_mm3'],expected_volume_mm3=vref,step_volume_rel=step['rel_error'],
        solids=solids,mesh_types=len(db),glb_instances=len(n)-5,glb_instanced_triangles=ntri,
        source_triangulated_mm3=vm,glb_volume_mm3=vg,glb_mesh_relative=vg/vm-1,
        glb_cad_relative=vg/step['volume_mm3']-1.,glb_versus_cad_within_1ppm=bool(abs(vg/step['volume_mm3']-1.)<1.e-6),
        valid=bool(step['valid']),max_vertex_roundtrip_error_mm=max(q['vertex_delta_max_mm']for q in rows),
        note='双层核对。GLB 顶点逐个核对 mm 到 m 的浮点转换，网格体积与剖分前源 STEP 的差值另列。')
    dump(report/(code+'_交付回读.json'),result)
    print(code,result,flush=True)
if __name__=='__main__':
    for code in sys.argv[1:]or 'ABC':check(code)
