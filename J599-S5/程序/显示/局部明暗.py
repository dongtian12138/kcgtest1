"""Local ambient visibility at GLB vertices, using exact package triangles.
Only an offline lighting attribute for the interactive inspection window."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parents[2]
def read(f):return json.loads(f.read_text())
def sha(f):
 with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
import numpy as np,base64,gzip,time
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
def probe(dst):
    p=dst/'视图'
    a,b=(p/'几何.js').read_text().split(';\nwindow.VERTICES=')
    d=json.loads(a.split('=',1)[1]);buf=gzip.decompress(base64.b64decode(json.loads(b.strip(' \n;'))))
    cells=d['parts'];raw=bytearray()
    def arr(i):return np.frombuffer(buf,dtype={5123:'<u2',5125:'<u4',5126:'<f4'}[i[2]],count=i[1]//(2 if i[2]==5123 else 4),offset=i[0]).reshape(-1,3)
    arrays=[]
    for t in cells:
        v,n,f=map(arr,t['a']);arrays.append((v*1000,n,f.astype('i4'),np.array(t['xyz'],'f4')))
    # Bake visibility using the closest installed state for each part.
    rng=np.random.default_rng(91405)
    scenes={}
    def getscene(socket,tag):
        if(socket,tag)in scenes:return scenes[socket,tag][0]
        scene=EmbreeScene();mesh=[]
        for t,(v,_,f,xyz) in zip(cells,arrays):
            if tag not in t['keys']or t['id'].startswith('S20')!=socket:continue
            V=(v[None]+xyz[:,None]).reshape(-1,3)
            F=(f[None]+len(v)*np.arange(len(xyz),dtype='i4')[:,None,None]).reshape(-1,3)
            mesh.append(TriangleMesh(scene,vertices=V,indices=F))
        scenes[socket,tag]=(scene,mesh)
        return scene
    t0=time.time()
    for t,(v,n,f,xyz)in zip(cells,arrays):
        tag=t['keys'][0];s=getscene(t['id'].startswith('S20'),tag)
        orig=v+n*.019+xyz[np.argmin(np.sum(xyz**2,axis=1))];a=rng.uniform(0,2*np.pi,len(v)).astype('f4')
        X=np.cross(n,np.where((np.abs(n[:,2])>.82)[:,None],[1.,0.,0.],[0.,0.,1.])).astype('f4')
        X/=np.maximum(1.e-12,np.linalg.norm(X,axis=1))[:,None];Y=np.cross(n,X)
        avg=np.zeros(len(v));N=48
        for j in range(N):
            q=a+2.39996323*j;z=(j+.5)/N
            w=(math.sqrt(1-z)*n+math.sqrt(z)*(np.cos(q)[:,None]*X+np.sin(q)[:,None]*Y)).astype('f4')
            ray=s.run(orig,w,output=1)
            avg+=np.where(ray['geomID']<0,1.,1.-np.exp(-np.maximum(0.,ray['tfar'])/3.2))
        avg/=N
        for j in range(2):
            r=f.ravel()
            avg=.59*avg+.41*np.bincount(r,weights=avg[np.roll(f,1,axis=1).ravel()],minlength=len(v))/np.maximum(1,np.bincount(r,minlength=len(v)))
        raw.extend(np.rint(np.clip(avg,0.,1.)*255).astype('u1').tobytes())
        if len(v)>50000:print(t['id'],len(v),round(time.time()-t0,1),flush=True)
    (p/'光照.js').write_text('window.AOLUT="'+base64.b64encode(raw).decode()+'";\n')
if __name__=='__main__':
 probe(root)
