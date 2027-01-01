"""Vector outlines in millimetres for the rear terminal guides and curved type marks.
No bitmap, batch number or manufacturer's trademark. Visual layer only.
"""
from pathlib import Path
import numpy as np,math,json
import shapely as sh
from shapely.geometry import LineString,Point,Polygon
from shapely.affinity import scale,translate
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'模型'))
from j599 import data,read_axes,config
root=data.parent
g=config['shell']['grip'];X=read_axes()
groups=np.split(np.arange(128),np.where(np.diff(X[:,1])>2)[0]+1)
assert len(groups)==13
# Short-stroke numeral outlines, normalized to 1 x 1.
DIGIT={
0:[(.25,0),(.73,0),(.98,.15),(.98,.85),(.73,1),(.25,1),(.02,.85),(.02,.15),(.25,0)],
1:[(.10,.78),(.54,1),(.54,0),(.15,0),(.9,0)],
2:[(.06,.8),(.25,1),(.75,1),(.97,.82),(.96,.65),(.12,.15),(.02,0),(.98,0)],
3:[(.05,.86),(.29,1),(.75,1),(.95,.86),(.93,.66),(.62,.51),(.41,.51),(.73,.51),(.98,.37),(.94,.13),(.75,0),(.27,0),(.05,.1)],
4:[(.80,0),(.8,1),(.02,.30),(1.01,.30)],
5:[(.98,1),(.07,1),(.04,.55),(.27,.60),(.78,.6),(.99,.45),(.97,.14),(.78,0),(.26,0),(.05,.14)],
6:[(.91,.86),(.72,1),(.30,1),(.04,.80),(.02,.16),(.23,0),(.77,0),(.98,.16),(.97,.43),(.76,.56),(.28,.56),(.06,.45)],
7:[(0,.99),(.99,.99),(.72,.75),(.45,.46),(.29,.19),(.24,0)],
8:[(.22,.53),(.02,.68),(.04,.86),(.24,1),(.77,1),(.97,.85),(.97,.66),(.77,.53),(.22,.53),(.02,.39),(.03,.14),(.23,0),(.77,0),(.98,.15),(.97,.4),(.77,.53)],
9:[(.03,.16),(.25,0),(.70,0),(.96,.18),(.98,.85),(.77,1),(.23,1),(.02,.83),(.03,.59),(.24,.46),(.72,.46),(.93,.58)]}
def glyph(num,center,h=.535):
    t=str(num);adv=h*.69
    objs=[]
    for i,n in enumerate(t):
        seq=np.array(DIGIT[int(n)])-[.5,.5]
        path=LineString(seq*[.47*h,h]+center+[adv*(i-.5*(len(t)-1)),0.])
        objs.append(path.buffer(.09*h,quad_segs=2,cap_style='round',join_style='round'))
    return sh.union_all(objs)
def guides():
    lines=[]
    for s in (1,-1):
        lines.append(np.array([(11.95,8.22),(10.98,7.10),(12.17,5.6),(12.17,-5.66),(11.01,-7.09),(12.12,-8.30)])*[s,1])
        lines.append(np.array([(9.52,12.42),(9.52,7.10),(9.19,6.),(9.79,4.83),(9.18,3.61),(9.79,2.41),(9.18,1.21),(9.79,0),
                            (9.18,-1.21),(9.79,-2.41),(9.18,-3.61),(9.79,-4.83),(9.19,-6.),(9.53,-7.12),(9.53,-12.42)])*[s,1])
    for j in range(2,10):
        a,b=groups[j:j+2];mid=(np.median(X[a,0])+np.median(X[b,0]))/2.
        coords=[]
        for i,sign in ((a,-1),(b,1)):
            for k in i:
                r=X[k,1]
                if abs(r)<=12.21:coords.append((mid+sign*.36,r))
        coords.sort(key=lambda v:-v[1])
        # Alternate columns extend different distances. Continue strokes toward the pale rim.
        coords.insert(0,(coords[0][0],16.))
        coords.append((coords[-1][0],-16.))
        lines.append(np.array(coords))
    marks=[LineString(w).buffer(.071,quad_segs=3,cap_style='round',join_style='mitre')for w in lines]
    marks+=[Point(*X[0]).buffer(.97,quad_segs=36).boundary.buffer(.082,quad_segs=4)]
    area=Point(0,0).buffer(15.41,quad_segs=160)
    aperture=sh.union_all([Point(*p).buffer(.792,quad_segs=16) for p in X])
    ink=sh.union_all(marks).intersection(area).difference(aperture)
    return ink,area,aperture
def labels(sign,ink,area,aperture):
    available=area.difference(ink.buffer(.034)).difference(aperture)
    # Match start and end numbers of each guide, with enough clearance from all openings.
    centers=np.array([(12.1,8.16),(11.60,-8.18),(10.42,10.18),(10.43,-10.12),
        (8.20,12.25),(8.25,-11.96),(6.12,13.56),(6.25,-13.22),(3.99,14.51),(4.01,-14.43),
        (2.02,13.29),(2.03,-13.29),(.02,14.39),(0.,-15.03),(-2.12,13.31),(-2.10,-13.31),
        (-4.02,14.49),(-4.01,-14.43),(-6.12,13.56),(-6.18,-13.24),(-8.21,12.25),(-8.24,-11.96),
        (-10.42,10.18),(-10.43,-10.12),(-12.1,8.16),(-11.46,-8.18),
        (14.96,1.12),(-13.03,1.13)])
    nums=[z+1 for ii in groups for z in (ii[0],ii[-1])]+[4,125]
    ret=[];positions={}
    opts=np.stack(np.meshgrid(np.arange(-.55,.56,.055),np.arange(-.65,.66,.065)),-1).reshape(-1,2)
    opts=opts[np.argsort((opts*opts).sum(1))]
    for num,center in zip(nums,centers):
        best=None
        for h in (.55,.48,.42,.36):
            base=glyph(num,[0.,0.],h)
            base=scale(base,xfact=sign,origin=(0,0))
            bx,by,bx1,by1=base.bounds
            safe=available
            sh.prepare(safe)
            boxes=sh.box(*(center[:,None]+np.array([bx,by])[:,None]+opts.T),
                         *(center[:,None]+np.array([bx1,by1])[:,None]+opts.T))
            possible=np.flatnonzero(sh.contains(safe,boxes))
            if len(possible):
                p=center+opts[possible[0]]
                best=translate(base,*p)
                positions[str(num)]=[round(float(x),4) for x in [*p,h]]
                break
        if best is None:raise ValueError(f'no space {num}')
        ret.append(best)
        available=available.difference(best.buffer(.036))
    return sh.union_all([ink]+ret),positions
def triangulate(shape):
    tris=sh.constrained_delaunay_triangles(shape)
    return np.array([np.asarray(t.exterior.coords)[:3,:]for t in tris.geoms if t.area>1.e-10])
def save(name,t,axis=1):
    v=t.reshape(-1,3)
    x=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    test=x[:,2]*axis if axis else (t[:,0,:2]*x[:,:2]).sum(1)
    f=np.arange(len(v),dtype=np.int32).reshape(-1,3)
    f[test<0]=f[test<0,::-1]
    folder=root/'构建/标识';folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/(name+'.npz'),v=v.astype('f4'),f=f)
    print(name,len(f))
def rear():
    ink,area,aperture=guides()
    record={}
    for name,sign,z in [('P26',1,30.334),('S20',-1,-30.744)]:
        shape,positions=labels(sign,ink,area,aperture)
        assert shape.intersection(aperture).area<1.e-8
        tr=triangulate(shape)
        assert abs(np.sum(np.abs((tr[:,1,0]-tr[:,0,0])*(tr[:,2,1]-tr[:,0,1])-(tr[:,1,1]-tr[:,0,1])*(tr[:,2,0]-tr[:,0,0])))/2-shape.area)<2.e-5
        save(name+'_ink',np.concatenate([tr,np.full(tr.shape[:2]+(1,),z)],2),sign)
        if sign==1:
            # Looking into the receptacle from the opposite end yields this same handedness.
            front=shape.difference(aperture.buffer(.063))
            pr=triangulate(front)
            save('S20_face_ink',np.concatenate([pr,np.full(pr.shape[:2]+(1,),-config['contact']['socket_face']+.012)],2),1)
        if sign==-1:
            openings=sh.union_all([Point(*p).buffer(.92,quad_segs=32)for p in X])
            front=shape.difference(openings)
            pr=triangulate(front)
            save('P26_face_ink',np.concatenate([pr,np.full(pr.shape[:2]+(1,),config['contact']['lip_c']-.016)],2),-1)
        record[name]=positions
    (root/'验证/图像').mkdir(exist_ok=True,parents=True)
    (root/'验证/图像/丝印标号.json').write_text(json.dumps(record,indent=2))
# One dot matrix stencil shared by the curved labels. The dot field is physical geometry.
dots={'J':['..###','...#.','...#.','...#.','...#.','#..#.','.##..'],
'5':['#####','#....','#....','####.','....#','....#','####.'],
'9':['.###.','#...#','#...#','.####','....#','...#.','.##..'],
'/':['....#','....#','...#.','..#..','.#...','#....','#....'],
'2':['.###.','#...#','....#','...#.','..#..','.#...','#####'],
'6':['..##.','.#...','#....','####.','#...#','#...#','.###.'],
'0':['.###.','#...#','#...#','#...#','#...#','#...#','.###.'],
'F':['#####','#....','#....','####.','#....','#....','#....'],
'3':['####.','....#','....#','.###.','....#','....#','####.'],
'P':['####.','#...#','#...#','####.','#....','#....','#....'],
'N':['#...#','##..#','##..#','#.#.#','#..##','#..##','#...#'],
'S':['.####','#....','#....','.###.','....#','....#','####.']}
def curved():
    for name,r,z,ang,step,stepY in [('P26',g['nose_radius']+.038,sum(g['blue'])/2.,g['print_center_deg'],.229,.270),
                                   ('S20',20.636,-sum(config['shell']['band_blue'])/2.,config['shell']['socket_mark_clock_deg'],.195,.214)]:
        label=config['identity']['plug'if name=='P26'else'receptacle']
        points=[]
        for i,ch in enumerate(label):
            for j,line in enumerate(dots[ch]):
                for k,m in enumerate(line):
                    if m!='#':continue
                    xx=step*(6*(i-(len(label)-1)/2)+k-2)
                    yy=stepY*(j-3)
                    points.append((xx,yy))
        # Round dots with short connecting bridges for strokes.
        disks=[Point(*p).buffer(step*.465,quad_segs=3)for p in points]
        for (x,y)in points:
            for nx,ny in ((step,0),(0,stepY)):
                if min((x+nx-p[0])**2+(y+ny-p[1])**2 for p in points)<1e-6:
                    disks.append(LineString([(x,y),(x+nx,y+ny)]).buffer(step*.327,quad_segs=2))
        tri=triangulate(sh.union_all(disks))
        a=np.deg2rad(ang)-tri[:,:,0]/r
        save(name+'_type',np.stack([r*np.cos(a),r*np.sin(a),z+tri[:,:,1]],2),0)
if __name__=='__main__':rear();curved()
