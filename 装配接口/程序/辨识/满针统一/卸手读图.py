"""Standalone cross-linked mechanical replay of the first high-load release.
All values are recorded signals, decimated for plotting only."""
from 进度 import *
def build():
    v='P57';t='C_L03';end=125;start=118
    p,g,o=paths(v,t);f=p/'finish';studies=[]
    for k,name in [('stock','原程序'),('keep_z','仅保持轴向目标'),('neutral','仅抵消腕部回弹')]:
        a=O/v/'释放运动'/f'{t}_{start}_{end}_{k}.json';r=read(a)
        base=D/v/'试段'/k/f'{t}_{start}_{end}'/'记录'
        main=k=='stock'
        h=raw(f/'m2_steps.f64'if main else base/'thread.f64',18)
        tip=raw((g if main else base)/'2.f64',22)
        rows=lines((f/'trajectory.csv.forces')if main else base/'trace.csv.forces')
        j=sum(int(x['steps'])for x in rows if 0<=int(x['index'])<=start)-1
        m=sum(int(x['steps'])for x in rows if 0<=int(x['index'])<=end)-1
        z=m-r['after_hold'];i=z+np.arange(-240,889)*32
        assert np.all(tip[z+1:m+1,[4,10,16]]==0.)and tip[z,[4,10,16]].max()>0.
        assert i[0]>j and i[-1]<=m
        values=np.column_stack((np.degrees(tip[i,3]-tip[j,3]),h[i,9],tip[i,2],1000.*(h[i,16]-h[j,16]),tip[i,7:20:6].max(1)))
        last=r['trajectory'][-1]
        studies.append(dict(name=name,mode=k,samples=np.round(values,6).tolist(),shaft=last['spin_deg'],
             sleeve=last['ring_on_socket_deg'],body=last['body_on_socket_deg'],dz=last['ring_on_socket_mm'],
             teeth=last['end_thread'],proof=sha(a)))
    data=json.dumps(studies,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    source=HERE/'卸手对照模板.html';dest=W/'交付件/满针统一/P58/卸手对照.html';dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(source.read_text().replace('__SERIES__',data))
    write(O/'P58/卸手读图.json',dict(schema=sha(source),reader=sha(Path(__file__)),html=sha(dest),model=v,
        trial=t,base_action=start,until=end,score=False,sha={h['mode']:h['proof']for h in studies}))
    print(dest.name,dest.stat().st_size)
if __name__=='__main__':assert __debug__;build()
