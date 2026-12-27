"""Frozen files are opened read-only. Do not load a controller or run an assembly."""
import csv, hashlib, re, json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from 旧件截面 import old, disk, root
paper=root/'资料'
baseline=root.parent/'J35螺纹修复与盲测/方法'
out=root/'验证'
def write_json(f,a):f.write_text(json.dumps(a,indent=2,ensure_ascii=False,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a))+'\n')
def contacts():
    pages=(paper/'D1560.txt').read_text().split('\f')
    doc={}
    for n in range(159,162):
        p=pages[n-1]
        for row in p.splitlines():
            m=re.findall(r'(\d{1,3})\s+([+\-]?\.\d+)\s*\([\d.]+\)\s*([+\-]?\.\d+)\s*\([\d.]+\)',row)
            for k,x,y in m:
                assert int(k) not in doc
                doc[int(k)]=[float(x),float(y),n-5]
    assert sorted(doc)==list(range(1,129)),sorted(set(range(1,129))-set(doc))
    assert re.search(r'25\s+-35\s+128\s+22D',pages[160])
    doc=np.array([doc[n] for n in sorted(doc)])
    arch=np.loadtxt(paper/'contact_positions_25_35.csv',delimiter=',',skiprows=1)
    assert np.array_equal(arch[:,[1,2,5]],doc)
    pin=doc[:,:2]*25.4
    # Shared world x right, y toward master when looking INTO receptacle. Flip the PLUG view once in x.
    socket=pin*[-1,1]
    axes=(baseline/'finish/points.hpp').read_text().split('axes[128][2]={')[1].split('};')[0]
    original=np.array([list(map(float,q.split(','))) for q in re.findall(r'\{([^}]+)\}',axes)])
    d=cdist(socket,original); match=d.argmin(1)
    assert d.min(1).max()<1.e-7 and len(set(match))==128
    with (root/'模型/contacts.csv').open('w') as fp:
        x=csv.writer(fp)
        x.writerow(['id','pin_face_x_mm','pin_face_y_mm','socket_x_mm','socket_y_mm','original_index_0','std_page'])
        for i,a in enumerate(np.c_[pin,socket]):
            x.writerow([i+1,*['%.4f'%v for v in a],match[i],int(doc[i,2])])
    s=cdist(pin,pin); np.fill_diagonal(s,np.inf)
    return dict(count=len(pin),size='22D',P_view='front of pin insert',N_master='+Y',
         original_error_mm=d.min(1).max(),pair_distance_min_mm=s.min(),extent_radius_mm=np.linalg.norm(pin,axis=1).max(),
         wrong_vertical_flip_count_above_01mm=int((cdist(socket*[1,-1],original).min(1)>.1).sum()))
def surfaces():
    a,b=[vt for k,vt in disk()]
    v,t=a
    # Uniform sampling on triangles is used for checking resolution, not fitting phase.
    def data(v):
        x,y,z=v.T; r=np.hypot(x,y); theta=np.arctan2(y,x)
        m=(z< -3.0)&(z> -7.8)&(r>19.48)
        return z[m],r[m],theta[m]
    z,r,a0=data(v)
    def center(u,rad):return np.angle(np.sum((rad-rad.mean())*np.exp(2j*np.pi*u/2.54)))*2.54/(2*np.pi)
    cen=center(z-7.62*a0/(2*np.pi),r)
    print('crest',cen,'trough,crest radius',r.min(),r.max(),len(z))
    def clip(p,z,r,theta):
        phi,k,RP=p
        q=(z-k*theta/(2*np.pi)-phi+k/6)%(k/3)-k/6
        return np.clip(RP+np.sqrt(3)*(k/12-np.abs(q)),19.5707,20.5359)-r
    opt=least_squares(clip,(cen,7.62,20.11),bounds=([cen-.6,7.4,19.91],[cen+.6,7.84,20.35]),args=(z,r,a0))
    def stats(p,z,r,ang):
        e=1000*clip(p,z,r,ang)
        return dict(n=len(e),error_um_p50_95_99_max=np.percentile(abs(e),[50,95,99,100]))
    def check(v,t):
        y=np.vstack([v,v[t].mean(axis=1),v[t[:,[1,2]]].mean(axis=1)])
        return stats(opt.x,*data(y))
    print('fit',opt.x,stats(opt.x,z,r,a0),check(v,t))
    def fit2(p):
        phi,RP,beta=p
        q=(z-7.62*a0/(2*np.pi)-phi+1.27)%2.54-1.27
        return np.clip(RP+np.tan(np.deg2rad(beta))*(.635-np.abs(q)),19.5707,20.5359)-r
    k=least_squares(fit2,(opt.x[0],opt.x[2],60.),bounds=([-4,19.9,40],[4,20.35,80]))
    print('alternative',k.x,np.percentile(abs(k.fun),[50,95,100]))
    dist={}
    for key in ['core','socket','nut']:
        v0=old[key+'v']; x,y,z=v0.T; r=np.hypot(x,y)
        if key=='core':
            id0=(r>17.89)&(r<18.9)&(z> -7.648)
            dist['TE_keys_s_range_mm']=[-z[id0].max(),-z[id0].min()]
            print('keys',dist['TE_keys_s_range_mm'],r[id0].min(),r[id0].max())
    return dict(fit_external_phi_lead_rp_mm=opt.x,vertices=stats(opt.x,*data(v)),withmidpoints=check(v,t),fixed_lead_fit_phi_rp_slope_deg=k.x,**dist)
def main():
    info={'pins':contacts(),'thread':surfaces()}
    bodies=ET.parse(baseline/'data/grasp.xml').findall('.//body')
    m={b.get('name'):float(b.find('inertial').get('mass'))*1000 for b in bodies if b.get('name') in ['ring','instrumented_tool']}
    info['baseline_g']=m
    info['reference_g']={'plug':75.4,'socket':96.5}
    print(info['pins'],m)
    write_json(out/'源件核对.json',info)
    src=[*sorted(paper.glob('*.pdf')),baseline/'data/grasp.xml',baseline/'finish/points.hpp',baseline/'finish/socket.bin',baseline/'finish/plant.hpp',root.parent/'J35配合优化/依据/real.npz']
    import os
    write_json(root/'资料/文件核对.json',{os.path.relpath(f,root):hashlib.sha256(f.read_bytes()).hexdigest() for f in src})
if __name__=='__main__':main()
