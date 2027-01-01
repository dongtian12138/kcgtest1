"""使用交付碰撞网格生成真实半剖线，用实体回读数据绘出相位曲线。"""
from 通用 import *
import numpy as np,trimesh,math
ink='#172d40';dim='#4b6170';line='#cdd9dc';paper='#f6f8f7'
teal='#188278';gold='#d68b28';sky='#6896b6';purple='#795f9d';black='#272e35'
def loops(solid,normal):
    segs=trimesh.intersections.mesh_plane(solid,normal,[0.,0.,0.])
    pts,idx=np.unique(np.round(segs.reshape(-1,3),8),axis=0,return_inverse=True)
    edges={}
    for i,j in idx.reshape(-1,2):
        if i==j:continue
        edges.setdefault(i,set()).add(j)
        edges.setdefault(j,set()).add(i)
    assert all(len(k)==2 for k in edges.values())
    while edges:
        first=next(iter(edges))
        chain=[first]
        prev=first
        while True:
            neighbours=edges.pop(chain[-1])
            nxt=min(v for v in neighbours if v!=prev)
            if nxt==first:break
            prev=chain[-1]
            chain.append(nxt)
        yield pts[chain]
def draw():
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1030" viewBox="0 0 1800 1030">',f'<rect width="1800" height="1030" fill="{paper}"/>']
    def text(x,y,txt,size=20,color=ink,weight=400,anchor='start'):
        s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Noto Sans CJK SC, Source Han Sans SC, Microsoft YaHei, sans-serif" font-weight="{weight}" font-size="{size}" fill="{color}">{txt}</text>')
    def path(vertices,stroke,fill='none',width=1.4,close=False,more=''):
        pts=' '.join(f'{x:.2f},{y:.2f}'for x,y in vertices)
        s.append(f'<path d="M{pts}'+('Z'if close else'')+f'" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" fill="{fill}" {more}/>')
    def rect(x,y,w,h,fill,stroke='none',radius=0):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" rx="{radius}"/>')
    def dot(x,y,r,c):
        s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
    text(52,50,'苏州闽航  J599      /      第 5 版                                    工程假设     ·     CAD 半剖与接触测量',18,dim,500)
    text(50,112,'螺套如何从前肩换到后止推面',43,ink,700)
    for j,(tag,color)in enumerate([('壳体',sky),('螺套',gold),('静止环',teal),('挡圈',purple),('随转尾环',black)]):
        px=904+162*j
        rect(px,82,19,19,color,radius=3)
        text(px+30,100,tag,20,ink,500)
    tables=[('core',sky),('nut',gold),('rear_stop',teal),('snap_ring',purple),('rear_collar',black)]
    with np.load(data/'表面/J599_contact.npz',allow_pickle=False)as a:
        meshes={tag:trimesh.Trimesh(a[tag+'_v'],a[tag+'_f'],process=False)for tag,col in tables}
    for j,(title,delta,deg,angle,state,desc) in enumerate([
            ('前肩贴合',0.,0.,180.012,'0.00','螺套内唇压前肩，背面留出游隙。'),
            ('后平面接载',1.05,0.,180.012,'1.05','随动平顶抵住静止环，挡圈向后限位。'),
            ('两面过顶',.80,90.-L['phase_deg'],180.012+L['phase_deg'],'0.80','两处平顶相对，极限后移量减少 0.25 mm。')]):
        left=50+574*j
        rect(left,155,552,410,'#ffffff',line,10)
        text(left+24,202,'0'+str(j+1),23,teal,700)
        text(left+80,202,title,26,ink,700)
        text(left+526,201,'x = '+state+' mm',21,ink,500,'end')
        x0=left+21
        scale=45.75
        x=lambda z:x0+(z-14.55)*scale
        y=lambda r:227+(24.12-r)*scale
        rect(x0,226,510,258,'#f0f4f5')
        s.append(f'<defs><clipPath id="crop{j}"><rect x="{x0}" y="226" width="510" height="258"/></clipPath></defs><g clip-path="url(#crop{j})">')
        for tag,col in tables:
            moving=tag in ('nut','rear_collar')
            theta=math.radians(angle+(deg if moving else 0.))
            radial=np.array([math.cos(theta),math.sin(theta),0.])
            normal=np.array([-math.sin(theta),math.cos(theta),0.])
            for pts in loops(meshes[tag],normal):
                rr=pts@radial
                if rr.mean()<0:continue
                zz=pts[:,2]+(delta if moving else 0.)
                if zz.max()<14.55 or zz.min()>25.75:continue
                poly=np.c_[x(zz),y(rr)]
                path(poly,ink,col,1.05,True)
        s.append('</g>')
        for z in (16,18,20,22,24):
            path([(x(z),484),(x(z),491)],dim,width=1.)
            text(x(z),508,str(z),15,dim,400,'middle')
        if j==0:
            x1,x2=x(18.70),x(19.75)
            yc=y(20.40)
            path([(x1,yc),(x2,yc)],ink,width=1.5)
            for xx,t in [(x1,1),(x2,-1)]:
                path([(xx,yc),(xx+t*6,yc-3),(xx+t*6,yc+3)],ink,ink,1,True)
            text((x1+x2)*.5,yc-6,'1.05',15,ink,600,'middle')
        else:
            xc=x(19.75 if j==1 else 19.50)
            yc=y(20.40)
            s.append(f'<circle cx="{xc}" cy="{yc}" r="12" fill="none" stroke="#fff" stroke-width="4"/>')
            s.append(f'<circle cx="{xc}" cy="{yc}" r="12" fill="none" stroke="{ink}" stroke-width="1.5"/>')
        text(left+24,542,desc,19,dim,400)
    text(54,597,'横轴为插头前沿至电缆端的位置 s（mm）。前两幅切在约 180°，末幅切过凸轮峰。黑环切到退扣槽，弹臂沿周向与本体相连。',18,dim)
    rect(50,625,1050,345,'white',line,10)
    text(78,670,'单个凸面的可用后移量（mm）',25,ink,700)
    text(1068,668,'实体配对取样    /    R = 20.40 mm',17,dim,500,'end')
    q=np.genfromtxt(report/'端面配对误差.csv',encoding='utf8',delimiter=',',skip_header=1)
    xx=lambda x:162+87.*(x+5.)
    yy=lambda y:720+600.*(1.05-y)
    for val in [1.05,.95,.85,.80]:
        y=yy(val)
        text(136,y+6,f'{val:.2f}',16,dim,400,'end')
        path([(162,y),(1032,y)],line,width=1.0)
    rect(xx(-L['crest_half_deg']),706,2.*L['crest_half_deg']*87.,173,'#eaf3f2')
    path(np.c_[xx(q[:,0]),yy(q[:,1])],teal,width=3.7)
    for u in (-5,-4,-2,0,2,4,5):
        text(xx(u),907,str(u)+'°',16,dim,400,'middle')
    for u in (-L['half_width_deg'],L['half_width_deg']):
        dot(xx(u),yy(1.05),5,teal)
    text(597,949,'两面中心线相位差 u',19,dim,500,'middle')
    text(597,779,'合成平顶 0.899°',18,ink,600,'middle')
    path([(597,796),(597,853)],teal,width=1.5)
    rect(1120,625,580,345,'white',line,10)
    text(1148,670,'偏载时局部压力上升',25,ink,700)
    text(1148,708,'轴向 100 N，按每条 1.70 mm 有效线长估算',19,dim)
    rows=read(mechanics/'承压与限位.json')['nominal_blend_inner']
    for j,row in enumerate(q for q in rows if q['axial_N']==100):
        yc=756+j*51
        text(1148,yc+6,str(row['loaded_tracks'])+' 条',19,ink,500)
        val=row['p0_MPa']
        rect(1217,yc-12,val*.26,21,teal if j==0 else '#b06c28' if j==1 else '#a44235',radius=2)
        text(1667,yc+6,f'{val:,.0f} MPa',19,ink,600,'end')
    text(1148,906,'按均质弹性接触筛查，尚未计入镀层、棱边和磨损。',17,dim)
    text(1148,938,'载荷分配、材料及寿命仍需实物核对。',17,dim)
    text(52,1010,'J599/26FJ35PN  ×  J599/20FJ35SN      ·      A / B / C 共用螺套与止推总成',17,dim)
    text(1698,1010,'内部假设结构，不能作为加工图。',17,dim,500,'end')
    s.append('</svg>')
    (report/'止推与配坡.svg').write_text('\n'.join(s),encoding='utf8')
if __name__=='__main__':draw()
