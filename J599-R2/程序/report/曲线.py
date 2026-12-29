"""Pure vector plots of release logs. Do not rescale either direction separately."""
import numpy as np,csv,json,math
from pathlib import Path
from j599.gauge import Clearance
from j599 import data
base=data.parent;out=base/'构建/图表';out.mkdir(exist_ok=True,parents=True)
tick='#46626c';grid='#d7e3e6';blue='#126586';brick='#b34b20';green='#1e7966';navy='#102e38'
def read(f):return np.genfromtxt(f,delimiter=',',names=True,encoding='utf-8-sig')
def vals(s):return json.loads((base/s).read_text())
def plot(name,X,Y,xt,yt,legends,fx,fy,h=260,mark=None,regions=[]):
    w=706;left=58;right=w-21;top=53;t=h-36
    x=lambda v:left+(right-left)*(v-X[0])/(X[1]-X[0])
    y=lambda v:t-(t-top)*(v-Y[0])/(Y[1]-Y[0])
    q=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Arial, Noto Sans CJK SC, sans-serif" font-size="12" fill="{tick}">']
    def lbl(u,v,s,end='start',color=tick,size=12,b=400):
        q.append(f'<text x="{u:.2f}" y="{v:.2f}" text-anchor="{end}" fill="{color}" font-weight="{b}" font-size="{size}">{s}</text>')
    def line(x1,y1,x2,y2,col,width=1,d="none"):
        q.append(f'<path stroke="{col}" fill="none" stroke-width="{width}" stroke-dasharray="{d}" d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}"/>')
    for a,b in regions:q.append(f'<rect x="{x(a):.2f}" y="{top}" width="{x(b)-x(a):.2f}" height="{t-top}" fill="#e2efec"/>')
    lbl(4,22,fy,'start',navy,14,600)
    for k in yt:
        line(left,y(k),right,y(k),grid if k!=0 else '#99b3b8',1)
        lbl(left-8,y(k)+4,f'{k:g}','end')
    for k in xt:
        line(x(k),t,x(k),t+4,tick)
        lbl(x(k),t+18,f'{k:g}','middle')
    line(left,t,right,t,'#9bb1b8')
    lbl(right,h-1,fx,'end')
    xleg=right
    for label,c,pts,dash in legends[::-1]:
        length=14*len(label)+31
        xleg-=length
        line(xleg,16,xleg+20,16,c,2.2,dash)
        lbl(xleg+25,21,label,'start',tick,12)
    for label,c,pts,dash in legends:
        assert np.min(pts[:,0])>=X[0]-1e-7 and np.max(pts[:,0])<=X[1]+1e-7,(name,label,'x')
        assert np.min(pts[:,1])>=Y[0]-1e-7 and np.max(pts[:,1])<=Y[1]+1e-7,(name,label,np.min(pts[:,1]),np.max(pts[:,1]))
        # Show interval extrema when several recorded points occupy one pixel.
        if len(pts)>2400:
            keep=[];n=735
            for a in np.array_split(pts,n):keep.extend(a[sorted(set([a[:,1].argmin(),a[:,1].argmax()]))])
            pts=np.array(keep)
        seg=' '.join('%.2f,%.2f'%(x(i),y(j))for i,j in pts)
        q.append(f'<polyline points="{seg}" stroke="{c}" stroke-width="1.65" stroke-dasharray="{dash}" fill="none" stroke-linejoin="round"/>')
    if mark is not None:
        line(left,y(mark[0]),right,y(mark[0]),brick,1.1,"5 4")
        lbl(right-6,y(mark[0])-7,mark[1],'end',brick,12,500)
    (out/(name+'.svg')).write_text(''.join(q)+'</svg>')
def main(keys=('lip_empty10_n400','lip_socket10_n400')):
    M=base/'验证/力学'
    curves=[]
    for k,c in zip(('fwd','rev'),(blue,brick)):
        a=read(M/('方向性/default_'+k+'.csv'))
        a=a[(a['time_s']>=.17-1e-7)&(a['time_s']<=.62+1e-7)]
        curves.append(('旋紧'if k=='fwd'else '旋松',c,np.c_[a['time_s'],a['effort_Nmm']*.001],'none'))
    plot('力矩差',(.17,.62),(-.04,.34),[.2,.3,.4,.5,.6],[0,.1,.2,.3],curves,'时间 / s','沿运动方向的驱动力矩 / N·m',264)
    for load in (True,False):
        curves=[]
        for k,c,id0 in zip(keys,(blue,brick),('A 空孔','B 装孔')):
            path=base/('构建/FEM/'+k+('/curve.json'if load else'/unload.json'))
            if not path.exists():return
            a=json.loads(path.read_text())
            curves.append((id0,c,np.array([[r['D_mm'],r['force_N']]for r in a]),'none'))
        if load:plot('载入',(14.22,15.03),(-.1,1.),[14.3,14.5,14.7,14.9,15.0],[0,.25,.5,.75,1],curves,'插合深度 / mm','压入 · 单孔轴向反力 / N',209)
        else:plot('退出',(14.22,15.03),(-1.3,1.0),[14.3,14.5,14.7,14.9,15.0],[-1,-.5,0,.5,1],curves,'插合深度 / mm，退出时从右往左读','退出 · 单孔轴向反力 / N',209)
    pair=read(data/'力学/pin.csv')
    u=pair['D_mm']
    curves=[('压入',blue,np.c_[u,pair['elastic_N']+pair['drag_in_N']],'none'),
       ('退出',brick,np.c_[u,pair['elastic_N']-pair['drag_out_N']],'none')]
    plot('单针行程',(11.28,12.5),(-.64,.83),[11.3,11.5,11.7,11.9,12.1,12.3,12.5],[-.6,-.4,-.2,0,.2,.4,.6,.8],curves,'插合深度 / mm','单对的轴向分量 / N',229)
    g=Clearance()
    angles=np.arange(0,120.001,.125)
    y=np.array([g.first(math.radians(p))for p in angles])
    plot('首碰',(0,120),(7.2,8.5),[0,20,40,60,80,100,120],[7.2,7.5,7.8,8.1,8.4],[('首次接触',blue,np.c_[angles,y],'none')],'初始角度 / °','零后移 · 首次碰牙深度 / mm',208,mark=(7.85,'7.85 mm'))
    curves=[];twists=[]
    for k,c,l in zip(('空孔','装孔','满针'),(blue,brick,green),('A 空孔','B 装孔','C 满针')):
        a=read(M/('整圈/'+k+'.csv'))
        curves.append((l,c,np.c_[a['t'],a['D']],{'空孔':'none','装孔':'6 3','满针':'2 2'}[k]))
        twists.append((l,c,np.c_[a['t'],a['drive']*.001],{'空孔':'none','装孔':'6 3','满针':'2 2'}[k]))
    plot('整圈',(0,7.5),(-.25,16.5),[0,1,2,3,4,5,6,7],[0,5,10,15],curves,'时间 / s','插头本体深度 / mm',193,regions=[(3.34,3.63)])
    plot('整圈矩',(0,7.5),(-1.6,2.55),[0,1,2,3,4,5,6,7],[-1,0,1,2],twists,'时间 / s','外部驱动力矩 / N·m',213,regions=[(3.34,3.63)])
if __name__=='__main__':
    import sys
    main(sys.argv[1:3])if len(sys.argv)>2 else main()
