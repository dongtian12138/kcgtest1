"""Reproducible acceleration structure derived from the existing hand CAD."""
from pathlib import Path
import hashlib,os,json,struct,tempfile,subprocess as sp,numpy as np
def prepare(src):
 src=Path(src);q=Path(__file__).resolve().parent
 b=src/'bin';b.mkdir(exist_ok=True)
 mesh=src/'data/surfaces.npz'
 stamp=hashlib.sha256()
 for p in [Path(__file__),q/'surface_build.cpp',q/'cable_surface.hpp',mesh,src/'data/source.json']:
  with p.open('rb')as fp:stamp.update(hashlib.file_digest(fp,'sha256').digest())
 name=b/('hand-'+stamp.hexdigest()[:18]+'.bvh')
 if name.exists():return name
 parts=json.loads((src/'data/source.json').read_text())['link_order'][8:]
 assert len(parts)==13
 with tempfile.TemporaryDirectory(dir=b) as tmp:
  tmp=Path(tmp)
  sp.run(['g++','-std=c++17','-O3','-fno-fast-math',q/'surface_build.cpp','-o',tmp/'prepare'],check=True)
  task=sp.Popen([tmp/'prepare',tmp/'cover'],stdin=sp.PIPE)
  with np.load(mesh) as z,task.stdin as f:
   for key in parts:
    v=z['finger_'+key+'_v'];tri=z['finger_'+key+'_f']
    t=np.ascontiguousarray(v[tri],dtype='<f8')
    assert np.isfinite(t).all() and t.shape==(len(tri),3,3)
    f.write(struct.pack('<Q',len(t)));f.write(t.data)
  if task.wait()!=0:raise RuntimeError('hand surface build')
  os.replace(tmp/'cover',name)
 return name
if __name__=='__main__':
 import sys
 print(prepare(Path(sys.argv[1]).resolve()))
