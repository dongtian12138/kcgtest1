"""Static glTF 2.0 exchange assemblies. Models are metric, z points toward the camera.
The dynamic contact model is separate. No external assets or vendor logos.
"""
import numpy as np,json,struct,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
src=root/'构建/mesh';target=root/'模型/交换'
target.mkdir(exist_ok=True,parents=True)
def build(code):
    metal=code!="A";full=code=="C"
    manifest=json.loads((src/'design.json').read_text())
    nodes=[{'name':'J599 25-35 N','rotation':[0.,-2**(-.5),0.,2**(-.5)],'translation':[.00875,0.,0.],
      'children':[1,2],'extras':{'designation':'J599/26FJ35PN + J599/20FJ35SN','metalPinCount':128 if full else 0,
      'socketContacts':128 if metal else 0,'state':'18 mm separation, shaft-expanded pin seals'if full else'18 mm separation, unplugged seal apertures'}},
      {'name':'J599/20FJ35SN','children':[]},{'name':'J599/26FJ35PN','translation':[0.,0.,.018],'children':[3,4,5,6]},
      {'name':'Body','children':[]},{'name':'Sleeve','children':[]},{'name':'Rotating face ring','children':[]},{'name':'Wave washer','children':[]}]
    groups={'socket':1,'plug':3,'ring':4,'drive':5,'wave':6}
    mats=[];meshes=[];views=[];ac=[];buf=bytearray()
    def accessor(a,t,position=False):
        while len(buf)%4:buf.append(0)
        a=np.ascontiguousarray(a)
        typ={np.dtype('float32'):5126,np.dtype('uint16'):5123,np.dtype('uint32'):5125}[a.dtype]
        views.append(dict(buffer=0,byteOffset=len(buf),byteLength=a.nbytes,target=34962 if t=='VEC3'else 34963))
        buf.extend(a.tobytes())
        arr=dict(bufferView=len(views)-1,componentType=typ,count=len(a),type=t)
        if position:arr.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        ac.append(arr)
        return len(ac)-1
    def material(p):
        k=p['kind'];c=p['paint']
        if p['name'].endswith('grommet'):c='#0eaf5d'
        if p['name']=='P26_moving':c='#9a886d'
        color=[(int(c[j:j+2],16)/255.)**2.2 for j in (1,3,5)]+[1.]
        m,r={'aluminum':(.83,.30),'copper':(.74,.33),'steel':(.82,.29),'ink':(.07,.40),'seal':(.01,.63)}.get(k,(.05,.48))
        params=dict(baseColorFactor=color,metallicFactor=m,roughnessFactor=r)
        for i,d in enumerate(mats):
            if d['pbrMetallicRoughness']==params:return i
        mats.append(dict(name=k+' · '+c,pbrMetallicRoughness=params,doubleSided=False))
        return len(mats)-1
    for p in manifest['parts']:
        if code not in p['mask']:continue
        name=p['name'];a=np.load(src/(name+'.npz'));v=a['v'].astype(float);f=a['f'].astype(int)
        A=v[f[:,1]]-v[f[:,0]];B=v[f[:,2]]-v[f[:,0]]
        n=np.cross(A,B);ok=np.linalg.norm(n,axis=1)>1.e-15
        f=f[ok];n=n[ok]
        ids,remap=np.unique(f,return_inverse=True);v=v[ids];f=remap.reshape(-1,3)
        nv=np.column_stack([np.bincount(f.ravel(),np.repeat(n[:,j],3),minlength=len(v))for j in range(3)])
        norm=np.linalg.norm(nv,axis=1)
        assert norm.min()>0,(name,norm.min())
        idx=f.ravel().astype('<u4' if len(v)>=65535 else '<u2')
        pos=accessor((v*.001).astype('<f4'),'VEC3',True)
        normals=accessor((nv/norm[:,None]).astype('<f4'),'VEC3')
        triangles=accessor(idx,'SCALAR')
        meshes.append({'name':name,'primitives':[dict(attributes={'POSITION':pos,'NORMAL':normals},indices=triangles,material=material(p),mode=4)]})
        for j,t in enumerate(p['xyz']):
            label=name+('_%03d'%(j+1) if len(p['xyz'])>1 else '')
            nodes[groups[p['group']]]['children'].append(len(nodes))
            nodes.append(dict(name=label,mesh=len(meshes)-1,translation=(np.array(t)*.001).tolist(),extras={'label':p['label'],'geometry':name,'decoration':p['art']}))
    while len(buf)%4:buf.append(0)
    result=dict(asset=dict(version='2.0',generator='J599 R2.3 assembly'),scene=0,scenes=[dict(nodes=[0])],
            nodes=nodes,meshes=meshes,materials=mats,accessors=ac,bufferViews=views,buffers=[dict(byteLength=len(buf))])
    a=json.dumps(result,ensure_ascii=False,separators=(',',':')).encode('utf-8');a+=b' '*((-len(a))%4)
    name='J599_pair'+dict(A='',B='_socket_metal',C='_full')[code]+'.glb'
    file=target/name
    with file.open('wb')as f:
        f.write(struct.pack('<4s4I',b'glTF',2,len(buf)+len(a)+28,len(a),0x4e4f534a));f.write(a)
        f.write(struct.pack('<II',len(buf),0x004e4942));f.write(buf)
    print(name,len(nodes),len(meshes),file.stat().st_size)
if __name__=='__main__':
    for tag in sys.argv[1:]or 'ABC':build(tag)
