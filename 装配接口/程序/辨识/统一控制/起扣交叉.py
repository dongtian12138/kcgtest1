"""Complete a two-by-two diagnostic at precisely the same early, forward
regrasp. Only existing command pairs and their crossed values are tested.
There is no criterion, score or controller switch derived from this test."""
import sys,shutil,os,datetime,ctypes,math
from pathlib import Path
from 封版 import sha,read,write
from 续到撤手 import once,run,table
from 比对实参 import report
from 指令与驱动 import raw
from 同握验算 import window
def prepare(U,v,t):
    w=U/'独立诊断'/v/t/'载荷';src=w/'nominal';d=report/v/'独立起步';f=d/(t+'_负载登记.json');s=read(f)
    a=read(d/(t+'_负载对照.json'));assert a['registered']==sha(f)and len(a['shared'])==8
    assert s['differences']=={'3':[12.,3.],'4':[.04,.06]}
    records={}
    for arm,col in [('low_at_normal_gain',3),('normal_at_low_gain',4)]:
        dst=w/arm;m=dst/'模型';source=src/'模型'
        assert not dst.exists() and shutil.disk_usage(U).free>305*2**30
        shutil.copytree(source,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        (m/'bin').mkdir()
        for z in (source/'bin').glob('*.bvh'):(m/'bin'/z.name).symlink_to(z.resolve())
        b=read(src/'build.json');k='finish/continuous.cpp'
        assert sha(src/'build.json')==s['builds']['nominal']and all(sha(m/n)==h for n,h in b['source'].items())
        marker='        if(mode==6 && reverse_next){'
        code=once((m/k).read_text(),marker,'''        std::array<double,COL> test_row{};
        if(j==at && mode==6 && !reverse_next){
            std::copy_n(r,COL,test_row.begin());
            for(int k=0;k<j;k++)if(table[k*COL]==6.){
                test_row[SELECT]=table[k*COL+SELECT];break;
            }
            r=test_row.data();
        }
'''.replace('SELECT',str(col))+marker)
        (m/k).write_text(code);b['source'][k]=b['changes'][k]=sha(m/k);write(dst/'build.json',b)
        records[arm]=dict(column=col,build=sha(dst/'build.json'))
    write(d/(t+'_交叉登记.json'),dict(case=t,version=v,software=sha(Path(__file__)),source=sha(f),arms=records,from_tray=False,
        question='At this same forward pose, which input changes the loaded path? No changes to any ground trial.',scored=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
def main(U,v,t,op):
    w=U/'独立诊断'/v/t/'载荷';src=w/'起点'/t;d=report/v/'独立起步';f=d/(t+'_负载登记.json');s=read(f)
    a=read(d/(t+'_交叉登记.json'));assert a['source']==sha(f)and a['software']==sha(Path(__file__))
    assert sha(src/'manifest.json')==s['input']
    if op!='verify':
        target=w/op;m=target/'模型'
        assert sha(target/'build.json')==a['arms'][op]['build']and all(sha(m/n)==h for n,h in read(target/'build.json')['source'].items())
        os.chdir(m);run(m,src,target/'记录',s['station'])
        flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
        if flush(None):raise OSError('flush')
        return
    docs={}
    for k,force,gain in [('low',3.,.06),('low_at_normal_gain',3.,.04),('normal_at_low_gain',12.,.06),('nominal',12.,.04)]:
        p=w/k/'记录';r=read(p/'run.json');assert not r['warnings'] and not table(p/'trace.csv.regrasp')
        lines=table(p/'trace.csv.forces');x=raw(p/'thread.f64',18);y=raw(p/'2.f64',22)
        assert len(x)==len(y)==sum(int(row['steps'])for row in lines)and int(lines[0]['index'])==s['station']
        assert float(table(p/'trace.csv.lock')[0]['thrust_N'])==force
        q=y[:,[19,13,7]]
        docs[k]=dict(thrust_N=force,gain=gain,trace=sha(p/'2.f64'),thread=sha(p/'thread.f64'),source=sha(p/'receipt.json'),first_mm=float(x[0,16]),
             ring_deg=math.degrees(float(lines[0]['spin1'])-float(lines[0]['spin0'])),end_mm=float(x[-1,16]),max_hand_N=float(q.max()),
             max100_N=max(window(q)),thread_peak_N=float(x[:,9].max()),guide_peak_N=max(float(t['max_guide'])for t in lines),events=table(p/'trace.csv.events'))
    assert len({r['first_mm']for r in docs.values()})==1
    write(d/(t+'_交叉结果.json'),dict(version=v,case=t,registration=sha(d/(t+'_交叉登记.json')),forward_pose=s['forward_source'],records=docs,scored=False))
    for name,r in docs.items():print(name,*(round(r[z],4) for z in ['thrust_N','gain','ring_deg','end_mm','thread_peak_N','max_hand_N','max100_N']))
if __name__=='__main__':
    assert __debug__;U=Path(sys.argv[1]).resolve();v,t,op=sys.argv[2:5]
    if op=='prepare':prepare(U,v,t)
    else:main(U,v,t,op)
