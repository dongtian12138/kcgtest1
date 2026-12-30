"""Assemble one controller-side model from published STEP tessellations and physics tables.
Adopt B4's original Ry(pi) ring coordinates and centred play coordinate.
"""
from pathlib import Path
import hashlib,struct,json,os,xml.etree.ElementTree as ET,shutil
import numpy as np
from 抓持 import te,j599,barrel
ROT=np.array([-1.,1.,-1.])
root=Path(__file__).resolve().parent
def sha(f):
    with open(f,'rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text())
def pack(a):return ' '.join('%.12g'%v for v in np.asarray(a).ravel())
def meshes(glb):
    # Source nodes store component coordinates in metres. Do not apply the
    # file's display transform or the 18 mm exploded inspection spacing.
    with open(glb,'rb')as f:
        magic,ver,sz,n,typ=struct.unpack('<4s4I',f.read(20))
        assert magic==b'glTF' and ver==2 and typ==0x4E4F534A
        doc=json.loads(f.read(n));sz2,bt=struct.unpack('<II',f.read(8));buf=f.read(sz2)
        assert bt==0x004E4942
    def get(i):
        a=doc['accessors'][i];view=doc['bufferViews'][a['bufferView']]
        t={5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]
        return np.frombuffer(buf,t,offset=view['byteOffset'],count=a['count']*(3 if a['type']=='VEC3'else 1)).reshape(-1,3)
    tab={}
    for m in doc['meshes']:
        p=m['primitives'][0]
        tab[m['name']]=(get(p['attributes']['POSITION'])*1000.,get(p['indices']).astype('<i4'))
    for nd in doc['nodes']:
        if 'mesh' in nd and not nd['extras']['decoration']:
            k=nd['extras']['geometry'];v,t=tab[k]
            yield k,v+np.asarray(nd['translation'])*1000,t
def merge(lst):
    x=[];y=[];count=0
    for v,t in lst:x.append(v);y.append(t+count);count+=len(v)
    return np.vstack(x).astype('<f4'),np.vstack(y).astype('<i4')
class Model:
    @classmethod
    def from_build(cls,meta):
        obj=cls(meta['target'],sample='observed_turn' in meta)
        if sha(obj.model/'spec.json')!=meta['law']['config']:
            raise ValueError('the model definition does not match this build')
        return obj
    def __init__(self,variant,sample=False):
        if variant not in ('TE','A','B','C'):raise ValueError(variant)
        self.variant=variant;self.te=variant=='TE'
        if sample and self.te:raise ValueError('No J599 observations apply to TE')
        self.sample=sample
        self.model=root.parent/('TE-D38999-J35-M3'if self.te else ('J599-S3'if sample else 'J599-R2'))/'模型'
        self.tag={'A':'empty','B':'socket','C':'populated','TE':'populated'}[variant]
        self.npairs=128 if self.tag=='populated' else 0
        self.spec=read(self.model/'spec.json')
        self.S=self.spec['shell'];self.L=self.spec['ratchet'];self.B=self.spec['contact']
        self.glb=self.model/'交换'/dict(A='J599_pair.glb',B='J599_pair_socket_metal.glb',C='J599_pair_full.glb',TE='M3_pair.glb')[variant]
        self.mass=read(self.model/'mass.json')['cad']
        self.half=self.S['ring_free_travel']/2
        self.core=self.mass['plug_full' if variant=='C' else'plug']
        self.ring=self.mass['ring' if self.te else 'rotating']
    def surface_archive(self,folder):
        parts={k:[]for k in ('body','core','band','nut','socket')}
        ring={'P26_coupling_ring','P26_blades','P26_keeper','P26_wave','P26_moving','P26_mark'}
        shell={'P26_housing','P26_fixed'}
        for k,v,t in meshes(self.glb):
            if k.startswith('S20_'):parts['socket'].append((v,t));continue
            if k in ring:parts['nut'].append(((v+[0.,0.,self.half])*ROT,t));continue
            parts['body'].append((v*ROT,t))
            if k in shell:parts['core'].append((v*ROT,t))
            if k=='P26_shield':parts['band'].append((v*ROT,t))
        url=folder/'data/surfaces.npz'
        with np.load(url,allow_pickle=False) as a:out={n:a[n]for n in a.files}
        out["keys"]=np.vstack([k[2] for k in self.keys])
        counts={}
        for k,p in parts.items():
            v,f=merge(p)
            counts[k]=[len(v),len(f)];out[k+'_v']=v;out[k+'_f']=f
        np.savez_compressed(url,**out)
        return counts
    def inertial(self,body,info,local_ring):
        centre=np.array(info['com_mm'])
        I=np.asarray(info['I_com_kg_mm2'])
        if local_ring:
            centre=(centre+np.array([0.,0.,self.half]))*ROT
            I=I*np.outer(ROT,ROT)
        v=body.find('inertial')
        v.set('mass',str(info['mass_g']*.001));v.set('pos',pack(centre))
        v.set('fullinertia',pack(I[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
    def scene(self,f,output):
        x=ET.parse(f);asset=x.find('./asset')
        plug=x.find('.//body[@name="instrumented_tool"]');ring=plug.find('./body[@name="ring"]')
        self.inertial(plug,self.core,False);self.inertial(ring,self.ring,True)
        S=self.S
        profiles=(te(S) if self.te else j599(S))
        def existing(key):return asset.find('./mesh[@name="'+key+'"]')
        def replace(key,v):
            m=existing(key);m.set('vertex',pack(v));m.attrib.pop('face',None)
        first=ring.find('geom[@name="nut_bound"]')
        for i,P in enumerate(profiles):
            key='nut_bound' if i==0 else 'm3_grip_'+str(i)
            if i:
                ET.SubElement(asset,'mesh',{'name':key})
                ET.SubElement(ring,'geom',{**first.attrib,'name':key,'mesh':key})
            replace(key,(P+[0.,0.,self.half])*ROT)
        from 导向 import install
        self.keys,self.face_stats=install(self,x,asset,replace,pack)
        r=S['rear_end_r'];L=S['plug_length']
        replace('thread_bound',barrel([(21.7678 if self.te else 23.96,S['Rrear']),(L-S['rear_land'],S['Rrear'])],96)*ROT)
        replace('seat',barrel([(L-S['rear_land'],r),(L-.70,r),(L,r-.6)],96)*ROT)
        replace('end',barrel([(L-.30,15.7734),(L,15.7734)],80)*ROT)
        if not self.te:
            # Ring cap is stationary in the J599 hypothesis.
            cap='m3_cap';g=plug.find('geom[@name="seat"]')
            ET.SubElement(asset,'mesh',{'name':cap})
            c=self.L['cap_start'];e=self.L['retainer_top'];R=self.L['cap_radius']
            replace(cap,barrel([(c,R-.10),(c+.10,R),(e-.19,R),(e,R-.19)],144)*ROT)
            ET.SubElement(plug,'geom',{**g.attrib,'name':cap,'mesh':cap})
        ET.indent(x,space='  ')
        x.write(output,encoding='utf8',xml_declaration=False)
        return len(profiles)
    def thread(self,out,step=.50):
        # Mesh file uses the Rx(pi) inspection frame. B4 uses Ry(pi),
        # and physical sleeve setback from the front stop is half-play.
        f=self.model/'表面'/('threads_%.2f.bin'%step)
        stats=[]
        with open(f,'rb')as src,open(out,'wb')as g:
            for i in range(2):
                N=np.fromfile(src,'<i4',2);n,m=N;N.tofile(g)
                v=np.fromfile(src,'<f8',n*3).reshape(-1,3)
                t=np.fromfile(src,'<i4',m*3).reshape(-1,3)
                if i:
                    v[:,:2]*=-1.
                    v[:,2]-=self.half
                v.tofile(g);t.tofile(g);stats.append(dict(vertices=int(n),faces=int(m)))
            assert not src.read(1)
        return dict(indexed=stats,step_deg=step,source_sha=sha(f),out_sha=sha(out))
