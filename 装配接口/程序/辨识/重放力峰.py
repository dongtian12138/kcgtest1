"""Constant-command refinement around the actual maximum 3-D finger load.
Replay the full registered sensor state from a recorded station. No grade.
"""
import os,sys,csv,hashlib,json,subprocess as sp,tempfile,argparse
from pathlib import Path
import numpy as np
from 整程 import read,sha,base
sys.path.insert(0,str(base/'程序'))
from 短窗复核 import compile_window
from 力峰时间 import windows

def test(model,p,dest,hz=7680,levels=16,ms=60):
    a=read(model/'model_provenance.json')
    assert a['source_nq']==30 and 'tail_contact'in a
    h=p.with_name(p.name+'-meter');inp=read(p/'input.json');s=read(h/'summary.json')
    for path,w in inp['source'].items():assert sha(model/path)==w,path
    assert s['evidence_sha']==sha(p/'result.json')
    sig=np.memmap(h/'2.f64','<f8','r').reshape(-1,22)
    assert sha(h/'2.f64')==s['stages']['finish']['file_sha256']
    f=p/'finish'
    with (f/'trajectory.csv.forces').open()as fp:
        acts=[q for q in csv.DictReader(fp)if int(q['index'])>=0]
    peak,num=np.unravel_index(sig[:,[7,13,19]].argmax(),(len(sig),3));time=sig[peak,0]
    first=max(0,peak-round(ms*hz/1000));last=min(len(sig),peak+1+round(ms*hz/1000))
    indices={int(x['index']):x for x in acts}
    opt=[int(k.name.split('_')[-1])for k in f.glob('trajectory.csv.at_*')]
    keys=[k for k in opt if k in indices and float(indices[k]['t0'])<sig[first,0]-.3/hz]
    if not keys:raise ValueError('no earlier station for this peak')
    key=max(keys);begin=int(np.searchsorted(sig[:,0],float(indices[key]['t0'])+.3/hz))
    end=next(idx for idx,i in indices.items()if float(i['t1'])>=sig[last-1,0]-.3/hz)
    print(p.name,key,end,peak,num,time,begin,last,flush=True)
    start=first-begin;stop=last-begin
    assert 0<=start<stop and abs((stop-start)/hz-(sig[last-1,0]-sig[first,0]+1./hz))<1.e-7
    dst=dest/(p.name+'.json');dest.mkdir(exist_ok=True,parents=True)
    receipt=dict(contact_logger=sha(base/'程序/辨识/力峰接触.hpp'),name=p.name,model=sha(model/'model_provenance.json'),input=sha(p/'input.json'),
        base_assembly=s['outcome'],source=s['evidence_sha'],raw=sha(h/'2.f64'),station=key,
        station_sha=sha(f/f'trajectory.csv.at_{key}'),step=int(peak),time_s=time,kit_digit=int(3-num),
        full_peak=bool(max(s['stages']['finish']['detail']['resultant_N']['max'])>=max(max(w['detail']['resultant_N']['max'])for w in s['stages'].values())),
        span_ms=ms,interval_s=[sig[first,0]-1./hz,sig[last-1,0]],replay_steps=stop,window_steps=stop-start,
        program=sha(Path(__file__)),control=sha(model/'finish/continuous.cpp'),compiler=sha(base/'程序/短窗复核.py'),
        measured=[],score_replaced=False)
    curves=[];allcontacts=[]
    with tempfile.TemporaryDirectory()as tmp:
        work=Path(tmp);lib=compile_window(model,work,observe=True)
        for level in [0]+[2**j for j in range(levels.bit_length())]:
            out=work/str(level);out.mkdir()
            env=dict(os.environ,SAMPLE_STEPS=str(stop),J35_REPLAY_END=str(end),SAMPLE_DIR=str(work),
                    SAMPLE_FIRST=str(start),SAMPLE_END=str(stop),SAMPLE_SCALE=str(level),
                    OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_WINDOW_THREAD','J35_BEARING_LOG'):env.pop(k,None)
            if (p/'orbit.json').is_file():env['F_ORBIT_LEDGER']=str(out/'orbit.f64')
            else:env.pop('F_ORBIT_LEDGER',None)
            sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,p,out,str(key),'4',lib],
               env=env,cwd=model,check=True)
            y=np.fromfile(out/'2.f64','<f8').reshape(-1,22)
            r=read(out/'run.json');assert not r['warnings']
            assert np.all(np.isfinite(y))
            if not level:
                assert np.array_equal(y,sig[begin:last]),(len(y),last-begin,'control prefix does not reproduce')
                receipt['same_steps']=True;receipt['frozen_controls']=sha(work/'actions')
                print('same inputs',len(y),flush=True);continue
            assert len(y)==level*(last-first)
            err=np.max(abs(y[level-1::level,0]-sig[first:last,0]))
            assert err<1.e-6
            if level==1:assert np.array_equal(y,sig[first:last]),'nominal command replay mismatch'
            raw=y[:,[19,13,7]]
            x=np.arange(len(raw)+1)/(level*hz)
            times=[1.,10.,100.]
            qty={str(int(d))+'ms_N':[]for d in times}
            for j in range(3):
                valid=[d for d in times if d*.001<=x[-1]]
                for t,w in zip(valid,windows(x,raw[:,j],valid)):
                    qty[str(int(t))+'ms_N'].append(float(w['peak_N']))
            values=dict(factor=level,hz=level*hz,steps=len(y),time_error_s=err,maximum=raw.max(0).tolist(),
               impulse=(raw.sum(0)/(level*hz)).tolist(),windows=qty,normal=y[:,[16,10,4]].max(0).tolist())
            with (work/'contacts.csv').open()as log:
                rows=list(csv.DictReader(log))
            assert rows
            values['peaks']=[]
            for fi in (1,2,3):
                slot=[r for r in rows if int(r['finger'])==fi]
                if not slot:
                    assert raw[:,fi-1].max()==0.;continue
                mx=max(float(r['F_N'])for r in slot)
                assert abs(mx-raw[:,fi-1].max())<1.e-8
                tip=[r for r in slot if float(r['F_N'])==mx]
                for r in tip:allcontacts.append(dict(factor=level,**r))
                assert len({(r['tick'],r['sub'])for r in tip})==1
                vectors=np.array([[float(r[k])for k in ('fx_N','fy_N','fz_N')]for r in tip])
                sum_vector=vectors.sum(axis=0)
                assert abs(np.linalg.norm(sum_vector)-mx)<1.e-7
                assert all(abs(np.linalg.norm(v)-np.hypot(float(r['normal_N']),float(r['tangential_N'])))<1.e-7 for r,v in zip(tip,vectors))
                axes={b:sum(float(r['axis_torque_Nmm'])for r in tip if r['body']==b)for b in ['sleeve','barrel']}
                values['peaks'].append(dict(kit=fi,time_s=float(tip[0]['time_s']),force_N=mx,
                    moment_about_ring_axis_Nmm=axes,force_on_connector_N=sum_vector.tolist(),
                    sum_normal_N=sum(float(r['normal_N'])for r in tip),
                    members=[(r['hand'],r['connector'],float(r['normal_N']),float(r['tangential_N']),float(r['gap_um']))for r in tip]))
            (work/'contacts.csv').unlink()
            receipt['measured'].append(values)
            interim=dst.with_suffix('.pending')
            interim.write_text(json.dumps(receipt,indent=1,ensure_ascii=False,allow_nan=False,default=lambda t:t.item()))
            np.savez_compressed(work/('peak_%d.npz'%level),filtered=y[:,[0,19,13,7,16,10,4]])

            z=raw.reshape(last-first,level,3)
            curves.append(np.c_[sig[first:last,0],np.full(len(z),level*hz),z.max(1),z.mean(1)])
            print(p.name,level,np.round(values['maximum'],4),np.round(qty['100ms_N'],4),flush=True)
        # Preserve all three force series and time stamps in this short window.
        bundle=dest/(p.name+'_窗口.npz')
        np.savez_compressed(bundle,**{k.stem:np.load(k,allow_pickle=False)['filtered']for k in work.glob('peak_*.npz')})
    np.savetxt(dst.with_suffix('.csv'),np.vstack(curves),delimiter=',',fmt='%.12g',header='t_s,Hz,max_F1,max_F2,max_F3,mean_F1,mean_F2,mean_F3',comments='')
    receipt['table']=sha(dst.with_suffix('.csv'))
    entry=dest/(p.name+'_接触.csv')
    with entry.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(allcontacts[0]),lineterminator='\n');w.writeheader();w.writerows(allcontacts)
    receipt['peak_contacts']=sha(entry);receipt['local_series']=sha(bundle)
    dst.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.item())+'\n')
    interim.unlink()
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--highest',type=int,choices=[2,4,8,16,32,64,128],default=16)
    p.add_argument('--half',type=int,default=60)
    a=p.parse_args();test(a.model.resolve(),a.run.resolve(),a.out.resolve(),levels=a.highest,ms=a.half)
