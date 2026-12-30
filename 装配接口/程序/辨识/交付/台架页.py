"""Build the L component viewer from the physical samples of each fixture.
The discrete event count is verified before any samples are decimated."""
from pathlib import Path
import sys,os,numpy as np,json,base64,hashlib,argparse,math,csv
root=Path(__file__).resolve().parents[3];ev=root/'验证/L整程';here=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def segment(v,t,hz,start,stop,sense,bound,index):
    t0=float(t[start-1,0]);theta=float(t[start-1,3])
    events=v[index]['events'];speed=v['rate_rad_s']
    slow=np.abs(t[start:stop,4]) < .05*speed
    delta=np.diff(np.r_[False,slow,False].astype('i1'))
    limits=[(int(x)+start,int(y)+start)for x,y in zip(np.where(delta>0)[0],np.where(delta<0)[0])if (y-x)*1000>=10*hz]
    displayed=[];inp=[]
    assert len(events)==len(limits)
    for (a,b),e in zip(limits,events):
        dist=math.degrees(sense*(float(t[a,3])-theta));dt=1000.*(b-a)/hz
        label='起动'if a==start else '终段'if b==stop else '脱牙后'if a>=bound else '行程中'
        if sense>0 and label=='行程中' and np.all(t[a:b,7]>0.):label='已抵肩'
        assert abs(dist-e['deg'])<1.e-7 and abs(e['duration_ms']-dt)<1.e-7
        assert (label=='行程中')==(e['kind']=='行程中'and not e.get('min_stop_N',0.)>0.)
        displayed.append(dict(type=label,begin_s=(a-start)/hz,end_s=(b-start)/hz,deg=dist,ms=dt,
            torque=float((sense*t[a:b,5]).max()),depth=float(t[a,1])))
        inp.append(np.arange(max(start-1,a-int(.015*hz)),min(stop,b+int(.015*hz)),max(1,hz//1500)))
    quantity=len([r for r in displayed if r['type']=='行程中'])
    assert quantity==(v[index]['in_travel']if sense>0 else v[index]['n'])
    # Preserve extrema within each 4 ms display bin in addition to the event windows.
    width=max(1,round(.004*hz));n=(stop-start)//width
    anchors=np.arange(n)*width+start;tests=[np.array([start-1,stop-1]),anchors]
    for c in (4,5,6,7):
        z=t[start:start+n*width,c].reshape(n,width)
        for fun in (np.argmin,np.argmax):tests.append(anchors+fun(z,axis=1))
    ids=np.unique(np.concatenate(tests+inp));w=t[ids]
    series=np.c_[w[:,0]-t0,np.degrees(sense*(w[:,3]-theta)),sense*w[:,5],sense*w[:,4],w[:,1],w[:,6],w[:,7],w[:,8],w[:,13]]
    assert np.isfinite(series).all()and abs(series[-1,1]-v[index]['travel_deg'])<1.e-5
    samples=base64.b64encode(series.astype('<f4').tobytes()).decode()
    return dict(physical=stop-start,retained=len(ids),data=samples,duration=float(series[-1,0]),travel=float(series[-1,1]),
       events=displayed,number=quantity,torque=float((sense*t[start:stop,5]).max()),
       landmark=(float(v['first_shoulder_s'])if sense>0 else v['mesh_free_by_s'])-t0)
def run(folder,strict):
    system=load(ev/'环境比对.json');data={};summary=[]
    for file in sorted((ev/'装配台架').glob('*_free_*.json')):
        rec=load(file);k=rec['model'];hz=rec['hz']
        assert rec['source_nq']==30 and rec['cycle_ok']and rec['isolated']
        assert rec['source_sha']==system['models'][k]['model_sha']
        t=np.load(folder/(file.stem+'.npy'),allow_pickle=False,mmap_mode='r')
        assert digest(t.tobytes())==rec['record_sha']and len(t)==rec['steps']
        assert np.max(abs(np.diff(t[:,0])-1/hz))<1.e-9
        turn=round(rec['reverse_start_s']*hz);stop=round((rec['reverse_start_s']-.77+.19)*hz)
        free=round(rec['mesh_free_by_s']*hz)-1
        opening=segment(rec,t,hz,turn,len(t),-1,free,'loosen')
        closing=segment(rec,t,hz,round(.19*hz),stop,1,stop,'tighten')
        control=load(root/'验证/平衡/装配台架'/file.name)
        assert control['law_sha']==rec['law_sha']and control['mesh_sha']==rec['mesh_sha']and control['input_sha256']==rec['input_sha256']
        meta=dict(model=k,hz=hz,holdMin=rec['hold_min_shoulder_N'],holdPairs=rec['hold_pairs'],
             depth=rec['D_max_mm'],exitAngle=rec['contact_to_clear_deg'],trial=sha(file),data_sha=rec['record_sha'],geometry=rec['source_sha'],
             reference_identical=rec['record_sha']==control['record_sha'],samples=len(t),speed=rec['rate_rad_s'],
             in_motion_tight=closing['number'],in_motion_release=opening['number'],after_contact=rec['tighten']['on_stop'])
        if ev.name=='L定版':
            proof=ev/'阻力复核'/file.name
            sep=load(proof);geom=sep['bound'];certificate=geom['projected']
            assert sep['report']==sha(file) and sep['record_sha']==rec['record_sha']
            # The raw nominal crossing can precede the last loaded step.
            # Keep both and show the late, conservative geometric certificate.
            with proof.with_name(proof.stem+'_原判敏感性.csv').open(encoding='utf-8-sig')as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==40 and certificate['positive_forces_after']==certificate['intersections_after']==0
            for label0,segment0,sign0 in [('tighten',closing,1),('loosen',opening,-1)]:
                table=[[float(a['speed_fraction'])*100.,float(a['min_duration_ms']),int(a['during_travel'])]for a in rows if int(a['direction'])==sign0]
                assert len(table)==20 and [5,10,segment0['number']]in table
                segment0['grid']=table
            assert geom['event_labels_same'] and geom['separation_recount']==opening['number']
            opening['landmark']=certificate['disjoint_through_end_s']-t[turn-1,0]
            meta.update(geometric=sha(proof),lastLoad=geom['last_loaded_angle_deg'],
                nominalAngle=geom['nominal_deg'],exitAngle=certificate['disjoint_through_end_deg'],
                crossingStepN=certificate['force_during_nominal_crossing_N'],afterNominal=certificate['positive_steps_after_nominal'])
            release=ev/'分离复核'/file.name
            if release.is_file():
                full=load(release)
                assert full['unchanged_rows']==len(t) and full['reference_record']==rec['record_sha']
                meta.update(fullExit=full['fully_separated'],extraMs=full['additional_ms'],holdReal=full['loaded_min'],
                    fullTrial=sha(release),exitTurn=full['release_to_exit_deg'])
        data.setdefault(k,{})[str(hz)]=dict(**meta,loosen=opening,tighten=closing)
        summary.append(meta)
    assert data
    if strict:assert len(data)==4 and all(len(a)==3 for a in data.values())
    obj={'sets':data,'total':len(summary),'corrected_bearing':ev.name=='L定版'}
    out=(here/'转动.in').read_text().replace('/*BODY*/{}',json.dumps(obj,allow_nan=False,ensure_ascii=False,separators=(',',':')))
    if ev.name=='L定版':out=out.replace('href="双环境核验.html"','href="止推修正核验.html"')
    result=root/('双向转动.html'if ev.name=='L定版'else'止推修正前检具.html')
    result.write_text(out)
    if ev.name=='L整程'and not (root/'验证/L定版/台架显示.json').is_file():
        (root/'双向转动.html').write_text(out)
    (ev/'台架显示.json').write_text(json.dumps(dict(checked=summary,display=sha(result),generator=sha(Path(__file__)),template=sha(here/'转动.in')),allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    print('Fixture view',len(summary),len(out),sum(int(v['reference_identical'])for v in summary),'matching traces')
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--strict',action='store_true');p.add_argument('--corrected',action='store_true');a=p.parse_args()
    if a.corrected:ev=root/'验证/L定版'
    run(a.raw,a.strict)
