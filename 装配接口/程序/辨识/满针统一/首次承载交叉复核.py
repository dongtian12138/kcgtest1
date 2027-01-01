"""Verify the timing-law comparison on the two competing late grips.
Each completed local start retains its original inputs. Do not form a
single trajectory, duration, or success statistic from these fragments."""
from 进度 import *
from 试段 import points,control
from 接触扇区 import get
from 封存 import reference_rows
from 受力全窗 import worst

variants=('continuous_feed','bearing_transfer')
signals=[('2.f64','',22,1),('thread.f64','m2_steps.f64',18,1),('trace.csv.guard','trajectory.csv.guard',78,32),
         ('trace.csv.sensing','trajectory.csv.sensing',14,32),('trace.csv.poses','trajectory.csv.poses',31,1),
         ('trace.csv.mesh','trajectory.csv.mesh',4,1)]
def summary(v,t,j,k):
    p,g,o=paths(v,t);arrays=[];records=[]
    start=sha(p/'finish'/f'trajectory.csv.at_{j}')
    previous=None;inputs=[]
    for method in variants:
        top,d,file=points(v,t,j,k,method)
        q=read(file);note=read(top/'登记.json')
        assert note==q['plan'] and not q['score'] and not note['scored']
        assert q['inputs']==sha(top/'登记.json')==read(d/'receipt.json')['registration']
        assert note['program']['program']==hashlib.sha256(control(v,method).encode()).hexdigest()
        assert note['inputs'][f'finish/trajectory.csv.at_{j}']==start
        inputs.append(note['inputs'])
        obs={}
        for label,data,w,rate in signals:
            sequence=get(v,d/label,w)
            assert hashlib.sha256(sequence).hexdigest()==q['streams'][label]['sha']
            obs[label]=sequence
        arrays.append(obs);f=obs['2.f64'];h=obs['thread.f64']
        assert len(f)==len(h)==q['count'] and not q['alerts'] and not q['fixture_steps']
        row=lines(d/'trace.csv.forces')[0]
        assert int(row['index'])==j and int(row['act'])==6
        records.append(dict(method=method,controller=note['program']['program'],report=sha(file),steps=len(f),turn_steps=int(row['steps']),
              peak=q['peak'],highest100ms_N=max(float(worst(f[:,i],100)[0])for i in (7,13,19)),
              advance_mm=float(row['depth1'])-float(row['depth0']),end_mm=q['depth_mm'],
              turn_deg=math.degrees(float(row['spin1'])-float(row['spin0'])),full_match=all(e['common']==e['rows'] for e in q['streams'].values())))
    assert inputs[0]==inputs[1]
    result={}
    for name,_,_,rate in signals:
        a,b=[x[name]for x in arrays];size=min(len(a),len(b));d=np.flatnonzero((a[:size].view('u8')!=b[:size].view('u8')).any(1))
        same=int(d[0])if len(d)else size
        result[name]=dict(lengths=[len(a),len(b)],prefix=same,equal=(same==len(a)==len(b)))
    if t=='C_L07':assert all(z['equal']for z in result.values())
    if t=='C_L13':assert records[1]['full_match'] and not records[0]['full_match']
    return dict(t=t,v=v,j=j,end=k,start=start,modes=records,evidence=result)
def trial():
    comp={}
    for v in ['P69','P73','P74']:
        x=D/v/'短测库/bearing_transfer';meta=read(x/'build.json')
        f=x/'slice.so';assert sha(f)==meta['binary']and sha(x/'slice.cpp')==meta['bounded']
        codes={}
        for key in ('.text','.rodata','.nv_fatbin'):
            data=sp.check_output(['objcopy','--dump-section',key+'=/dev/stdout',f,'/dev/null'])
            assert data;codes[key]=hashlib.sha256(data).hexdigest()
        comp[v]=dict(whole=meta['binary'],program=meta['program'],pilot=meta['bounded'],sections=codes)
    assert len({(v['program'],v['pilot'],canonical(v['sections']))for v in comp.values()})==1
    data=[summary('P69','C_L13',223,228),summary('P73','C_L07',193,193)]
    write(O/'P74/传力时序双点.json',dict(graded=False,reader=sha(Path(__file__)),builds=comp,cases=data,
          signal_screen=sha(O/'P73/初传矩先后.json')))
    for r in data:
        print(r['t'],r['evidence']['2.f64'],[(z['method'],z['advance_mm'],max(z['peak']))for z in r['modes']])
if __name__=='__main__':assert __debug__;trial()
