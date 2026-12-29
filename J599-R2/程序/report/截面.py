"""Sections from the actual R2 CAD component meshes and axisymmetric FEM boundary loops."""
from j599 import data,config
from pathlib import Path
import math,json,numpy as np,shapely as sh,trimesh
from shapely.geometry import Polygon,box
from scipy.spatial import cKDTree
from shapely.ops import polygonize
root=data.parent;src=root/'构建/mesh';dest=root/'构建/图表';dest.mkdir(exist_ok=True)
S=config['shell'];B=config['contact'];L=config['ratchet']
dark='#142f39';grey='#465e66';metal='#bfcfce';navy='#25464d';shell='#9cb2bb';ink='#655d4e';amber='#eaa757';green='#249576'
def section(name,angle_deg,cut):
    a=np.load(src/(name+'.npz'))
    ang=math.radians(angle_deg)
    m=trimesh.Trimesh(a['v'],a['f'],process=False)
    normal=np.array([-math.sin(ang),math.cos(ang),0.])
    seg=trimesh.intersections.mesh_plane(m,normal,.00137*normal)
    line=np.stack([seg[:,:,2],(seg@np.array([math.cos(ang),math.sin(ang),0.]))],axis=-1)
    pts=line.reshape(-1,2);ids=np.arange(len(pts))
    for i,j in cKDTree(pts).query_pairs(1.e-5,output_type='ndarray'):
        if ids[i]!=ids[j]:ids[ids==ids[i]]=ids[j]
    pairs=ids.reshape(-1,2)
    s=pts[pairs[pairs[:,0]!=pairs[:,1]]]
    rings=list(polygonize(sh.union_all(sh.linestrings(s))))
    shapes=[];x1,y1=s[:,0].T;x2,y2=s[:,1].T
    for p in rings:
        x,y=p.representative_point().coords[0];ok=(y1>y)!=(y2>y)
        inside=np.count_nonzero(x1[ok]+(x2[ok]-x1[ok])*(y-y1[ok])/(y2[ok]-y1[ok])>x)%2
        if inside and p.area>1.e-8:shapes.append(p.intersection(cut))
    p=sh.union_all(shapes)
    assert not p.is_empty and p.is_valid,name
    return p
def svg(w,h):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" font-family="Arial, Noto Sans CJK SC, sans-serif" font-size="13" fill="{dark}">'
def path(p,x,y,fill,col=dark,weight=.75):
    def draw(coords):
        return 'M'+'L'.join('%.3f %.3f'%(x(a),y(b)) for a,b in coords)+'Z'
    s=''
    for poly in sh.get_parts(p):
        if not isinstance(poly,Polygon)or poly.area<1.e-10:continue
        s+=draw(poly.exterior.coords)
        for inner in poly.interiors:s+=draw(inner.coords)
    return f'<path d="{s}" fill="{fill}" stroke="{col}" stroke-width="{weight}" fill-rule="evenodd" stroke-linejoin="round"/>'
def band():
    # The meridian passes through a snap hook and a drive lug. The physical azimuth
    # is recorded explicitly because the intersection of a wave washer varies with it.
    v=svg(720,420)
    v+='<rect width="720" height="420" rx="8" fill="#f0f4f3"/>'
    x=lambda z:57+(24.45-z)*56;y=lambda r:373-(r-18.00)*56
    cut=box(14.0,18.12,24.45,23.97)
    curves=[('P26_housing',shell),('P26_coupling_ring','#d3cbb8'),('P26_fixed','#5b7172'),('P26_moving',green),('P26_wave',amber)]
    for name,c in curves:
        p=section(name,45.,cut);v+=path(p,x,y,c)
        print(name,'area',round(p.area,5),flush=True)
    for txt,tx,ty,a,b in [('静棘轮及尾环',82,31,23.66,21.39),('动棘轮',259,30,20.53,21.83),('波形垫圈',370,30,18.59,20.68),('连接螺套',542,30,16.82,22.57),('本体与挡肩',471,400,17.18,18.65),('轴向游隙',602,400,17.32,19.75),('尾端卡扣',198,400,21.65,18.80)]:
        q=(y(b)+ty)/2
        v+=f'<path d="M{tx} {ty+6 if ty<100 else ty-17} V{q:.2f} L{x(a):.2f} {y(b):.2f}" fill="none" stroke="#264952" stroke-width=".95"/><circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="3" fill="{dark}" stroke="#fff"/><text text-anchor="middle" x="{tx}" y="{ty}" font-weight="600">{txt}</text>'
    v+='<path d="M655 27h35l-7-4m7 4l-7 4" stroke="#6c7c80" fill="none"/><text x="598" y="31" font-size="11" fill="#526d75">对接方向</text>'
    (dest/'机构剖面.svg').write_text(v+'</svg>')
def tooth():
    h=L['height'];k=L['broad_fraction'];n=L['count']
    x0=17;pitch=224
    v=svg(720,153)
    coords=[]
    for i in range(4):
        coords+=[(x0+pitch*i,79.),(x0+pitch*(i+k),79.-h*119)]
    cs=coords[:-1]
    def pts(p):return ' '.join('%.2f,%.2f'%t for t in p)
    v+=f'<polygon points="{pts([(17,32)]+cs+[(689,32)])}" fill="#5b7172" stroke="{dark}" stroke-width=".85"/>'
    v+=f'<polygon points="{pts([(17,103)]+cs+[(689,103)])}" fill="{green}" stroke="{dark}" stroke-width=".85"/>'
    v+='<text x="18" y="20" fill="#596e75">端齿沿圆周展开</text><text x="690" y="20" fill="#596e75" text-anchor="end">同一参考齿形 · 三个周期</text>'
    a=x0+pitch*(1+k);b=x0+2*pitch
    v+=f'<path d="M{x0+pitch} 106v16m{a} -16v16m{b} -16v16M{x0+pitch} 115h{pitch}" stroke="#597880" stroke-width="1" fill="none"/>'
    v+=f'<text x="{x0+pitch*(1+k/2)}" y="139" text-anchor="middle">缓坡 {360*k/n:.2f}°</text><text x="{b+2}" y="139" text-anchor="middle">陡坡 {360*(1-k)/n:.2f}°</text>'
    (dest/'齿廓.svg').write_text(v+'</svg>')
def hole(key,metallic):
    m=root/'构建/FEM'/key;d=np.load(m/'field.npz');a=d['coords'][-1]
    indices=d['trace'];links=dict(indices);q=[indices[0,0]]
    while links[q[-1]]!=q[0]:q.append(links[q[-1]])
    r,z=a[q].T
    p=Polygon(np.c_[S['shoulder']-z,r]);assert p.is_valid
    v=svg(352,242);v+='<rect width="352" height="242" rx="7" fill="#f0f4f3"/>'
    x=lambda a:57+71*a
    a=B['socket_face'];b=a+B['land'];r=B['bore_d']/2;r1=B['entry_d']/2;d=B['cup_entry'];u=1.2725054
    face=Polygon([(a,u),(d,u),(d,r),(b+r1-r,r),(b,r1),(a,r1)])
    seat=box(d,.79,3.95,u);housing=box(-.55,.395,0,u)
    layers=[(p,green),(seat,'#b8c8c4'),(housing,'#b8c8c4'),(face,'#44555c')]
    if metallic:
        for name in ('S20_hood','S20_leaf'):
            k=section(name,0.,box(-3.95,0.,-1.10,u))
            from shapely.affinity import scale
            layers.append((scale(k,xfact=-1,origin=(0,0)),amber))
    for sign in (1,-1):
        y=lambda b:129-sign*b*68.
        for s,f in layers:v+=path(s,x,y,f,'#26464b',.68)
    v+='<path d="M15 129H339" stroke="#7c9194" fill="none" stroke-width=".8" stroke-dasharray="6,3"/>'
    v+=f'<text x="17" y="24" font-size="14" font-weight="600">{"B　插座装有金属插孔"if metallic else"A　插座空孔"}</text>'
    v+=f'<text x="17" y="234" font-size="11.5" fill="#3d555d">{"黄色为插孔护筒与簧片，前端仍无插针" if metallic else "绿色胶唇越过狭窄入口，在空腔内张开"}</text>'
    (dest/('装孔.svg'if metallic else '空孔.svg')).write_text(v+'</svg>')
if __name__=='__main__':
    band();tooth();hole('lip_empty10_n400',False);hole('lip_socket10_n400',True)
