"""Read the exact released sample windows. Compare mechanical and
algorithm decisions without changing the decision or delaying motion."""
from pathlib import Path
import argparse,json,csv,math,sys,os,hashlib
import numpy as np
from 整程 import sha,read
def digest(u):return hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
def compare(r,key,tag,ver=None):
    m=read(r/'manifest.json')
    if ver is None:
        with np.load(r/'控制报文.npz',allow_pickle=False)as z:t=z['meas'].T
        assert digest(t)==m['finish/trajectory.csv.sensing']
        with np.load(r/'分配输入.npz',allow_pickle=False)as z:zero=z['data'][1]
        assert len(t)==len(zero)
        source=sha(r/'分配输入.npz')
    else:
        ver=read(ver);assert ver['receipt']['trial_manifest']==sha(r/'manifest.json')
        t=np.memmap(r/'finish/trajectory.csv.sensing','<f8','r').reshape(-1,14)
        assert sha(r/'finish/trajectory.csv.sensing')==m['finish/trajectory.csv.sensing']
        f=r/'finish/trajectory.csv.guard';source=sha(f)
        assert source==m['finish/trajectory.csv.guard']
        g=np.memmap(f,'<f8','r').reshape(-1,78)
        assert np.array_equal(g[:,:2],t[:,:2]);zero=g[:,5]
    assert np.all(np.diff(t[:,0])==32)
    def rows(ext):
        i='finish/trajectory.csv.'+ext;assert sha(r/i)==m[i]
        with (r/i).open()as fh:return list(csv.DictReader(fh))
    q=rows('qualification');R=rows('reserve')
    approved=[x for x in q if int(x['current'])]
    assert read(r/'result.json').get('hold') and len(approved)>0
    out=[]
    for vote in approved:
        turn=int(vote['turn']);p,=[u for u in R if int(u['turn'])==turn]
        action=int(p['index']);s=int(vote['settle_blocks']);assert 0<=s<=10 and p['valid']=='1'
        j=np.where((zero==1)&(t[:,1]<action))[0];z=t[j[t[j,1]==t[j[-1],1]],2:4]
        noise=np.maximum(np.std(z,axis=0,ddof=1),[.05,.005]);base=z.mean(0)
        cut=600+24*s
        u=t[t[:,1]==action][:cut];assert len(u)==cut
        y=u[:,[2,3,5]].copy();y[:,:2]-=base
        lim=np.r_[3*math.sqrt(2)*noise,.2+1.e-8]
        def stable(end):
            a=y[end-48:end-24].mean(0);b=y[end-24:end].mean(0)
            delta=np.abs(b-a)
            return dict(previous=a.tolist(),measured=b.tolist(),delta=delta.tolist(),within=(delta<=lim).tolist(),satisfied=bool((delta<=lim).all()))
        last=stable(cut)
        assert abs(last['measured'][0]-float(p['braked_N']))<1.e-7
        assert abs(last['measured'][1]-float(p['braked_Nm']))<1.e-8
        assert abs(y[0,2]-last['measured'][2]-float(p['arm_roll_deg']))<1.e-7
        work=float(-np.diff(y[:,2])@(.5*(y[1:,1]+y[:-1,1]))*(math.pi/180))
        assert abs(work-float(p['net_work_J']))<1.e-8
        rho=-1000.*last['measured'][1]/last['measured'][0]
        spread=3*(1000*noise[1]+abs(rho)*noise[0])/(last['measured'][0]-3*noise[0])
        assert abs(rho-float(p['lever_mm']))<2.e-7 and abs(spread-float(p['spread_mm']))<2.e-7
        res=dict(tag=tag,case=key,turn=turn,action=action,pulse=read(r/'result.json')['outcome'],
              seat_ever=bool(read(r/'result.json')['checks']['seat_reaction_seen']),
              threshold=lim.tolist(),zero_packets=len(z),extra=s,first=stable(600),last=last,
              lever_mm=rho,spread_mm=spread,work_J=work,force_offset=base.tolist(),
              entered_by_positive=p['positive']=='1',work_path=bool((vote['prior']=='1'or rho>20*(.45-.00762/(.020*math.tau))/(1+.45*.00762/(.020*math.tau)))and vote['above_work']=='1'),
              support_retest=vote['pressure_test']=='1',authorized=True,passed_original=read(r/'result.json')['outcome']=='SEATED_AND_LOADED',unmodified_result=sha(r/'result.json'),
              sensing=m['finish/trajectory.csv.sensing'],zero_input=source,
              decision=m['finish/trajectory.csv.qualification'],response=m['finish/trajectory.csv.reserve'])
        out.append(res)
    return out
def collect(l,archive,proof):
    stock=l/'辨识/控制器/finish/continuous.cpp';s=stock.read_text()
    assert 'w.q-before_brake.q'in s and 'settle_blocks>=10'in s and 'waiting_for_rest=unresolved;'in s
    d=proof/'制动对照';d.mkdir(exist_ok=True,parents=True)
    tests=[];legacy=[]
    for folder in sorted((l/'辨识/运行').glob('*/*/*')):
        if not (folder/'result.json').exists():continue
        if read(folder/'result.json')['outcome']!='SEATED_AND_LOADED':continue
        that='/'.join(folder.parts[-3:]);legacy+=compare(folder,that,'M2')
    assert len({k['case']for k in legacy})==32
    for p in sorted((proof/'整程').glob('*.json')):
        doc=read(p)
        if not doc.get('hold')or not (proof/'撤手条件'/p.name).exists():continue
        if not read(proof/'撤手条件'/p.name)['actual']['approved']:continue
        assert doc['mission']==sha(stock)
        tests+=compare(archive/p.stem,p.stem,doc['variant'],p)
    h=dict(source=sha(stock),program=sha(Path(__file__)),legacy=legacy,replayed=tests,
          interpretation='The original stillness comparison is reported even for branches which did not require it. No predicted re-score.')
    for k in ('legacy','replayed'):
        rows=h[k];print(k,len(rows),sum(e['last']['satisfied']for e in rows),sum(e['last']['within'][1]for e in rows),flush=True)
    q=d/'静稳窗.json';q.with_suffix('.part').write_text(json.dumps(h,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    q.with_suffix('.part').replace(q)
    with (d/'许可窗口.csv').open('w',encoding='utf-8-sig',newline='')as fp:
        wr=csv.writer(fp,lineterminator='\n')
        wr.writerow(['版本','工况','动作','全程曾抵肩','额外等待块','轴向力均值差N','回矩均值差Nm','腕角均值差度','轴向界N','力矩界Nm','角度界度','符合静稳条件','回矩路径','做功路径','启用差压'])
        for t in legacy+tests:wr.writerow([t['tag'],t['case'],t['action'],t['seat_ever'],t['extra'],*t['last']['delta'],*t['threshold'],t['last']['satisfied'],t['entered_by_positive'],t['work_path'],t['support_retest']])
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('project','archive','proof'):a.add_argument(k,type=Path)
    ns=a.parse_args();collect(ns.project.resolve(),ns.archive.resolve(),ns.proof.resolve())
