"""Offline dashboard. Fresh trials, local episodes and the original registrations
are never pooled. All values come from checked summaries."""
from pathlib import Path
import hashlib,json,sys,html
here=Path(__file__).resolve().parent;root=here.parents[2];ev=root/'验证/换抓'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def payload(local):
    data=[];cases=[]
    title={'A':'J599 · 无针空座','B':'J599 · 无针有插孔','C':'J599 · 满针','TE':'TE · 满针'}
    files=[(f,False)for f in sorted((ev/'地面/整程').glob('*.json'),key=lambda x:(x.stem!='A_L05',x.stem))]
    files+=[(f,True)for f in sorted((ev/'提前验证/地面/整程').glob('*.json'))]
    for f,early in files:
        a=read(f);k=a['name'];proof_dir=f.parent.parent
        if local:
            if not(proof_dir/'显示回读'/f.name).exists():continue
            if not(proof_dir/'手臂安装'/f.name).exists():continue
        u=a['force_check'];window=u['window']if u else None
        peaks=a['simultaneous']
        turn=[t for t in a.get('ring_ledger',[])if t['kind']==6]
        ext=proof_dir/'离手保持'/f.name;loaded=read(ext)if ext.is_file()else None
        if loaded:assert loaded['evidence']==a['receipt']['trial_result']
        ring=[sum(x['with_0_to_3_fingers'][j]for x in turn)for j in range(4)]
        cases.append(dict(id=(k+'_E'if early else k),trial=k,early=early,label=k+(' · 提前换抓'if early else ' · 复握'),title=title[a['variant']],grade=a['grade'],time=a['elapsed'],legit=a['native_ok'],
           ext=loaded['windows'][-1]if loaded else None,ring=ring,over30=a['forces']['任一超30秒'],over15=a['forces']['任一超15秒'],
           stage=peaks,window=window,mechanical=a['mechanical_observation'],retreat=a.get('actual_retreat_mm'),checks=a['checks'],
           turns=turn,alarm=[v for v in a.get('events',[])if int(v['event'])>0],source=sha(f),reason=a['reason'],key=a['case'],
           pin=a['pin_pairs'],late_contact=bool(a['cable_ledger']['events']),equivalent=a.get('post_hoc_suffix',{}).get('all_equal')))
    for name,desc in [('A_L05_active','复握'),('A_L05_shift','回腕偏移 0.2°'),('A_L05_brake','腕机限转'),
            ('C_L01_active','复握'),('TE_L09_active','复握'),('TE_L09_phase','按槽位复位'),('TE_L09_rear','复位并外移')]:
        f=ev/'终检'/(name+'.json');r=read(f)
        assert r['scored']==False and r['fresh_start']==False
        g=r['terminal'];k=r['case'];s=r['second'];t=g['stages'];hold=r['hold']
        st=next(a for a in t if a['index']==int(r['regrasp'][0]['open']))
        end=next(a for a in t if a['index']==int(r['regrasp'][-1]['open']))
        data.append(dict(id=k,name=name,title=title[k.split('_')[0]],desc=desc,overall=g['peak_finger_F123_N'],second=s['peak_finger_F123_N'],
          avg=s['mean_peak']['100'],start=st['depth_mm'],end=end['depth_mm'],distance=end['depth_mm']-st['depth_mm'],left=15.0114-end['depth_mm'],
          fixed=s['flange_steps'],alarm=len(r['alarms']),view=r['views'],hold=hold['min_stop_N']if hold else None,stages=t,
          obs=r['held_after_retreat'],auth=r['release_permitted'],retreat=r['release_to_end_z_mm'],original=[int(x['original'])for x in r['regrasp']],
          source=sha(f),proof=hold,shared=r['common_high_rate'],reference=g['turn']))
    b=[]
    for key,desc in [('shoulder5','原支承对照'),('light','低载复握')]:
        f=ev/'整段'/('B_L05_'+key+'.json');r=read(f);x=r['measurements']
        b.append(dict(label=desc,grip=x['peak_finger_F123_N'],feed=x['stages'][-1]['depth_mm']-x['start_depth_mm'],
                      stop=x['peak_stop_N'],alarm=len(r['alarm']),sha=sha(f)))
    old=read(ev/'原控制收尾.json')
    for k,v in old['results'].items():
        f=root/'验证/L定版/整程'/(k+'.json')
        assert v['record']==sha(f)
    return dict(episodes=data,full=cases,b=b,local=local,baseline=len(old['results']),deferred=len(old['pending']))
def generate(path,local):
    j=json.dumps(payload(local),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    page=here.joinpath('复握视图.in').read_text().replace('@@data@@',j.replace('</','<\\/'))
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.part')
    tmp.write_text(page);tmp.replace(path)
    print(path.name,len(j),sha(path)[:15])
if __name__=='__main__':
    assert __debug__
    generate(root/'地面算法验证.html',False)
    if len(sys.argv)>1:generate(Path(sys.argv[1])/'装配对照.html',True)
