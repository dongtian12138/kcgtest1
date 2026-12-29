"""CAD-synchronous guide mouths, key sweeps and four board through-slots.
All axes are taken from the same spec as the solid model. +s points to the plug cable.
"""
from pathlib import Path
import math,json,xml.etree.ElementTree as ET
import numpy as np,shapely as sh
from shapely.geometry import Point,Polygon,LineString
from scipy.spatial import ConvexHull
from 抓持 import rotate,quad,barrel
pi=np.pi
def circle(R,N):
    t=np.arange(N)*(2*pi/N)
    return Polygon(np.c_[R*np.cos(t),R*np.sin(t)])
def flange(S):
    w=S['flange_width']/2
    if 'flange_chamfer'in S:
        x=w-S['flange_chamfer']
        flange=Polygon([(x,w),(-x,w),(-w,x),(-w,-x),(-x,-w),(x,-w),(w,-x),(w,x)])
    else:
        flange=Polygon([(-w,-w),(-w,w),(w,w),(w,-w)]).intersection(circle(S['flange_clip_circle'],256))
    q=flange.difference(circle(18.90,72))
    cc=sum(S['flange_hole_pitch'])/4.
    r=S['flange_slot_width']/2.
    offset=(S['flange_slot_total']/2-r)/math.sqrt(2.)
    for i in (-1,1):
        for j in (-1,1):
            path=LineString([(i*(cc+d),j*(cc+d)) for d in (-offset,offset)])
            q=q.difference(path.buffer(r,quad_segs=10))
    assert q.is_valid and len(q.interiors)==5
    triangles=sh.get_parts(sh.constrained_delaunay_triangles(q))
    assert not any(t.area<1.e-7 for t in triangles)
    assert abs(q.area-sum(r.area for r in triangles))<1.e-6
    positions=np.asarray([np.array(p.exterior.coords[:3]) for p in triangles])
    areas=[float(p.area) for p in triangles]
    z0=-S['flange_end'];z1=z0+S['flange_thickness']
    v=np.concatenate([np.concatenate([positions,np.full((len(positions),3,1),z)],axis=2) for z in (z0,z1)],axis=1)
    return v,dict(triangles=len(v),projected_area_mm2=q.area,minimum_triangle_mm2=min(areas),z_mm=[z0,z1],cutouts=5,
        max_slot_chord_mm=r*(1-math.cos(pi/40)))
def key(index,S):
    a=(90.+S['N_angles_deg'][index])*pi/180
    r=S['Roverkey'];lo=S['Rguide']-.12;w=.5*S['key_widths'][index]
    z0=S['key_front'];z1=S['key_rear']
    hi=math.asin(w/r);t=np.linspace(-hi,hi,6)
    pts=np.vstack([np.c_[r*np.cos(t),r*np.sin(t)],[[lo,w],[lo,-w]]])
    p=rotate(np.vstack([np.c_[pts,np.full(len(pts),z)]for z in (z0,z1)]),a)
    seg=np.arange(8)
    edges=np.vstack([np.c_[seg,(seg+1)%8]+8*i for i in (0,1)]+[np.c_[seg,seg+8]])
    u=np.array([-math.sin(a),math.cos(a),0.])
    sides=np.c_[np.vstack([u,-u]),np.full(2,-S['slot_widths'][index]/2)]
    return p,sides,edges
def guide(S,n=232):
    lo=S['Rsocket'];hi=S['Rslot'];R=S['Rsocket']+S['entry_chamfer']
    outer=19.5707
    angles=np.radians(np.r_[S['N_angles_deg'],360.])+pi/2
    widths=np.array(S['slot_widths']+S['slot_widths'][:1])*.5
    section=[]
    def border(i,k):
        a=angles[i];b=angles[i+1]
        if not k:return lambda r:(a+math.asin(widths[i]/r),b-math.asin(widths[i+1]/r))
        return lambda r:(a-math.asin(widths[i]/r),a+math.asin(widths[i]/r))
    max_error=0.
    for k in (False,True):
        for i in range(5):
            limits=border(i,k)
            z=0. if k else -S['entry_chamfer']
            floor=hi if k else lo
            a,b=limits(floor)
            count=max(3,math.ceil((b-a)*n/(2*pi)))
            # Interior vertices use fixed azimuth. Only the two key faces
            # are planar, i.e. constant tangential offset for every radius.
            theta=np.linspace(a,b,count+1)
            def edge(r):
                t=theta.copy();t[0],t[-1]=limits(r)
                return t
            layers=[(floor,-13.843),(floor,z),(outer,-13.843),(outer,0)]
            if not k:layers.append((R,0.))
            for r,s in layers:
                assert np.all(np.diff(edge(r))>0.)
                max_error=max(max_error,r*(1.-math.cos(.5*np.max(np.diff(edge(r))))))
            for j in range(count):
                section.append(np.vstack([quad(s,r,edge(r)[j:j+2]) for r,s in layers]))
    return section,max_error
def install(model,x,asset,replace,pack):
    S=model.S
    wall,error=guide(S)
    plate,stat=flange(S)
    slot=x.find('./worldbody/body[@name="socket"]')
    assert slot is not None
    prior=[]
    for g in list(slot.findall('geom')):
        if g.get('name','').startswith(('wall','guard_plate_')):
            k=g.attrib['mesh']
            prior.append(g.attrib);slot.remove(g)
            ref=asset.find('./mesh[@name="'+k+'"]')
            asset.remove(ref)
    assert len(prior) in (82,390)
    mode=next((q for q in prior if q['name'].startswith('guard_plate_')),dict(type='mesh',contype='0',conaffinity='2',
              solref='.001 1',solimp='.996 .9999 .05',condim='3',friction='.45 .08 .001'))
    for prefix,lst,base in [('wall',wall,prior[0]),('guard_plate_',plate,mode)]:
        for i,v in enumerate(lst):
            name=prefix+str(i);k='b'+str(i) if prefix=='wall' else name
            ET.SubElement(asset,'mesh',dict(name=k,vertex=pack(v)))
            ET.SubElement(slot,'geom',dict(base,name=name,mesh=k))
    replace('outer',barrel([(0.,S['Rguide']),(S['key_rear'],S['Rguide'])],256))
    keys=[]
    plug=x.find('.//body[@name="instrumented_tool"]')
    for i,j in enumerate([3,2,1,0,4]):
        k=plug.find('geom[@name="key'+str(i)+'"]')
        old=np.fromstring(asset.find('mesh[@name="'+k.attrib['mesh']+'"]').get('vertex'),sep=' ').reshape(-1,3)
        v,planes,edges=key(j,S)
        assert np.linalg.norm(old[:,:2].mean(0)-v[:,:2].mean(0))<1.
        replace(k.attrib['mesh'],v)
        keys.append((len(v),len(edges),v,planes,edges))
    stat.update(wall_cells=len(wall),wall_end_mm=13.843,guide_max_chord_mm=error,pilot_chord_mm=S['Rguide']*(1-np.cos(pi/256)),
        max_lug_chord_mm=S['Roverkey']*(1-np.cos(math.asin(max(S['key_widths'])/(2*S['Roverkey']))/5)))
    return keys,stat
def audit(dst,keys,S):
    p=dst/'physics/geometry_data.hpp';raw=p.read_text()
    fmt=lambda a:json.dumps(a.round(12).tolist(),separators=(',',':')).replace('[','{').replace(']','}')
    defs=['{'+str(n)+','+str(m)+','+fmt(v)+','+fmt(a)+','+fmt(edges)+'}'for n,m,v,a,edges in keys]
    left=raw.index('keys[] = ')+len('keys[] = ')
    p.write_text(raw[:left]+'{\n'+',\n'.join(defs)+'\n}'+raw[raw.index(';',left):])
    p=dst/'physics/audit.hpp'
    p.write_text(p.read_text().replace('19.0373 - std::sqrt',str(S['Rslot'])+' - std::sqrt'))
