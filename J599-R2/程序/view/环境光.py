"""Ambient visibility from the tessellated part groups. Only a colour attribute; no collision data."""
from pathlib import Path
import numpy as np, json, trimesh, time
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from j599 import data
folder=data.parent/'构建/mesh'
def load(name,lite=False):
    key='lite_'+name if lite and (folder/('lite_'+name+'.npz')).exists() else name
    m=np.load(folder/(key+'.npz'))
    return key,m['v'].astype(np.float32),m['f'].astype(np.int32)
def bake(group):
    start=time.time();scene=EmbreeScene();shapes=[]
    source=[o for o in json.loads((data/'parts.json').read_text())if (o['group']=='socket')==(group=='socket')]
    for o in source:
        n,v,f=load(o['name'],True)
        pos=np.array(o['xyz'],dtype='f4')
        if len(pos)>1:
            f=(f[None,:,:]+np.arange(len(pos),dtype=np.int32)[:,None,None]*len(v)).reshape(-1,3)
            v=(v[None]+pos[:,None]).reshape(-1,3)
        shapes.append(TriangleMesh(scene,vertices=v,indices=f))
    rng=np.random.default_rng(92535)
    for o in source:
        if o['material']=='ink' or o['name'] in ('P26_bond','S20_bond'):continue
        n,v,f=load(o['name'],True)
        pos=np.array(o['xyz'],dtype='f4')
        shift=pos[np.argmin((pos**2).sum(1))]
        if n.startswith('lite_') and len(pos)==1 and len(v)>10000:continue
        tri=trimesh.Trimesh(v,f,process=False)
        normals=tri.vertex_normals.astype('f4')
        ku=(abs(normals[:,2])>.8)
        x=np.cross(normals,np.where(ku[:,None],[1.,0.,0.],[0.,0.,1.])).astype('f4')
        x/=np.maximum(1.e-12,np.linalg.norm(x,axis=1))[:,None];y=np.cross(normals,x)
        count=32
        a=rng.uniform(0,2*np.pi,size=len(v)).astype('f4')
        orig=(v+shift+normals*.026).astype('f4')
        avg=np.zeros(len(v))
        for j in range(count):
            theta=a+2.39996323*j
            sq=(j+.5)/count
            dirs=(normals*np.sqrt(1-sq)+np.sqrt(sq)*(np.cos(theta)[:,None]*x+np.sin(theta)[:,None]*y)).astype('f4')
            out=scene.run(orig,dirs,output=1)
            d=out['tfar']
            avg+=np.where(out['geomID']<0,1.,1.-np.exp(-np.maximum(0,d)/2.6))
        avg/=count
        for _ in range(2):
            z=f.ravel()
            avg=.54*avg+.46*np.bincount(z,weights=avg[np.roll(f,1,axis=1).ravel()],minlength=len(v))/np.maximum(1,np.bincount(z,minlength=len(v)))
        vis=np.rint(np.clip(avg,0.,1.)*255).astype(np.uint8)
        np.save(folder/(n+'.ao.npy'),vis)
        print(n,len(v),np.mean(vis).round(1),round(time.time()-start,1),flush=True)
if __name__=='__main__':bake('socket');bake('plug')

