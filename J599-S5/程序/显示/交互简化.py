"""Smaller display-only meshes used while dragging, never read by the solver or exchanged as CAD."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parents[2]
def read(f):return json.loads(f.read_text())
def sha(f):
 with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
import numpy as np,gzip,base64,time
from vtkmodules.vtkFiltersCore import vtkQuadricDecimation,vtkPolyDataNormals,vtkCleanPolyData,vtkTriangleFilter
from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
from scipy.spatial import cKDTree
def reduce_mesh(v,f,ao,wanted):
    g=vtkPolyData();p=vtkPoints();p.SetData(numpy_to_vtk(v,deep=True));g.SetPoints(p)
    cells=vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,f.size+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(f.astype(np.int64).ravel(),deep=True))
    g.SetPolys(cells)
    clean=vtkCleanPolyData();clean.SetInputData(g);clean.ToleranceIsAbsoluteOn();clean.SetAbsoluteTolerance(.00007);clean.ConvertPolysToLinesOff();clean.ConvertLinesToPointsOff()
    dec=vtkQuadricDecimation();dec.SetInputConnection(clean.GetOutputPort());dec.SetTargetReduction(min(.99,max(0.,1-wanted/len(f))));dec.VolumePreservationOn()
    nor=vtkPolyDataNormals();nor.SetInputConnection(dec.GetOutputPort());nor.SplittingOn();nor.SetFeatureAngle(35);nor.ComputePointNormalsOn();nor.ComputeCellNormalsOff();nor.Update()
    s=nor.GetOutput()
    q=vtk_to_numpy(s.GetPoints().GetData()).astype('<f4')
    t=vtk_to_numpy(s.GetPolys().GetConnectivityArray()).reshape(-1,3).astype('<u4')
    n=vtk_to_numpy(s.GetPointData().GetNormals()).astype('<f4')
    assert np.isfinite(q).all() and np.isfinite(n).all() and len(q)>0 and t.max()<len(q)
    e,k=cKDTree(v).query(q,k=1)
    a=ao[k]
    return q,n,t,a
def bake(d):
    p=d/'视图';info=[]
    a,b=(p/'几何.js').read_text().split(';\nwindow.VERTICES=')
    x=json.loads(a.split('=',1)[1]);buf=gzip.decompress(base64.b64decode(json.loads(b.strip(' \n;'))))
    ao=np.frombuffer(base64.b64decode((p/'光照.js').read_text().split('"')[1]),np.uint8)
    out=bytearray();start=time.time()
    def arr(i):return np.frombuffer(buf,dtype={5123:'<u2',5125:'<u4',5126:'<f4'}[i[2]],count=i[1]//(2 if i[2]==5123 else 4),offset=i[0]).reshape(-1,3)
    for item in x['parts']:
        v,n,f=map(arr,item['a']);s=ao[:len(v)];ao=ao[len(v):]
        wanted=108 if len(item['xyz'])>1 else dict(P26_rear_stop=5900,P26_rear_collar=7000,P26_snap_ring=3200,P26_coupling_ring=26000,S20_housing=20600,P26_housing=15500,P26_grommet=7400,S20_grommet=7100,P26_seal_support_full=4100,P26_seal_support=4100,S20_face=6200).get(item['id'],max(690,min(5200,len(f)//8)))
        if len(f)<wanted+1:info.append(None);continue
        xyz,normals,tri,colors=reduce_mesh(v*1000.,f,s,wanted)
        r=[]
        for q in [xyz,normals,tri,colors]:
            out.extend(b'\0'*(-len(out)%4))
            r.append([len(out),q.size])
            out.extend(q.tobytes())
        info.append(r)
        print(item['id'],len(f),len(tri),round(time.time()-start,1),flush=True)
    enc=base64.b64encode(gzip.compress(out,compresslevel=5,mtime=0)).decode()
    (p/'交互.js').write_text('window.SIMPLE='+json.dumps(info,separators=(',',':'))+';window.LIGHTSPEED="'+enc+'";\n')
if __name__=="__main__":bake(root)
