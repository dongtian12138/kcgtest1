"""单件自然剖分收敛。只细分曲面，不缩放或移动顶点，不写回总装。"""
from 实体库 import *
from OCP.BRepMesh import BRepMesh_IncrementalMesh
def check():
    parts={p['name']:p for p in family()}
    rows=[]
    for name in ('S20_sleeve','P26_pin','P26_collet'):
        p=parts[name]
        for scale in (1.,2.,4.,8.,16.):
            s=loadp(data/p['file'])
            chord=.002/(scale**2)
            angle=.155/scale
            BRepMesh_IncrementalMesh(s.wrapped,chord,False,angle,False)
            v,f=s.tessellate(.4)
            v=np.array([q.toTuple()for q in v],dtype='<f4')
            f=np.asarray(f)
            tri=v[f].astype(float)
            value=np.einsum('ij,ij->',tri[:,0,:],np.cross(tri[:,1,:],tri[:,2,:]))/6.
            count=len(p['xyz'])
            err=value-p['volume']
            rows.append(dict(part=name,refinement=scale,chord_mm=chord,angle_rad=angle,
                unit_triangles=len(f),instances=count,instanced_triangles=len(f)*count,
                relative_volume_error=err/p['volume'],aggregate_delta_mm3=err*count))
            print(name,scale,len(f),err/p['volume'],flush=True)
    savecsv(report/'局部剖分收敛.csv',rows)
if __name__=='__main__':check()
