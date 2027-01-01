"""Offline index of independently verified experiments from the tray.
No incomplete runs, resumed segments or inserted completion poses."""
from 公用 import *
import 可取证
def row(v,t):
    case=O/v/'记录'/t
    z=可取证.check(v,t)
    a=read(case/'整程.json');b=read(case/'登记.json')
    c=read(case/'指力.json');w=read(case/'控制标尺.json')
    assert a['controller']==b['controller']
    file=case/'保持60秒.json'
    mark=read(file) if file.exists()else None
    tab=case/'接触分解.json';turns=read(tab)['records']if tab.exists()else[]
    pack=[]
    for i in turns:
        pack.append(dict(id=i['index'],drive=i['mode']==6,depth=i['depth_mm'],delta=i['advance_mm'],spin=i['relative_deg'],
            peak=i['hand_peak_N'],mean=i['hand_100ms_N'],torque=i['torque100_Nm'],geom=sum(i['normal']),friction=sum(i['friction']),
            stop=i['max_stop'],pairs=i['min_pins'],fixture=i['fixture_samples']))
    release=[q for q in a['openings']if q['permit']]
    times=[dict(id=q['finger'],levels=[q['windows'][str(d)]['N']for d in [0,1,10,100]],at=q['windows']['0']['from_step']['clock']) for q in c['all']]
    assert all(abs(x['levels'][0]-a['peak'][k])<1.e-6 for k,x in enumerate(times))
    vdir=W/'交付件/满针统一'/v
    movie=all(f.is_file()for f in [vdir/'实手回放.html',vdir/'回放数据'/(t+'.js'),O/v/'帧核对/显示回读'/(t+'.json')])
    if z['approved']:assert release and mark['observed']
    reference=case/'操作力量级.json'
    if reference.is_file():
        info=read(reference)
        assert info['physics']==sha(case/'整程.json')and info['nominal_cut_N']==15. and len(info['over_s'])==3
        fifteen=info['over_s']
    else:fifteen=None
    return dict(t=t,version=v,lab=b['lab'],quality=b['quality'],case=b['case'],trajectory=z['receipt'],controller=z['controller'],
            code=z['execution'],motion=z['sensor'],grade=a['original'],reason=a['reason'],passed=z['short'],complete=z['approved'],hold=mark and mark['summary'],
            release=release,alerts=a['alarms'],gaps=a.get('geometry'),end=a['end_depth_mm'],stop=a['end_seat_N'],pairs=a['end_pairs'],
            maxPairs=a['max_pairs'],peak=a['peak'],mean=a['peak100'],duration=a['over30_ms'],fifteen=fifteen,drives=a['max_drive_abs'],forces=times,turns=pack,review=w['release'],
            movie=movie,fixture=a['fixture_count'],wires=a['wire_entries'],confirmed=sha(case/'整程.json'),config=sha(case/'实际装载.json'))
def create(v):
    folder=O/v;dest=W/'交付件/满针统一'/v;dest.mkdir(parents=True,exist_ok=True)
    trials=[]
    extra=any((folder/'记录').glob('C_H??/登记.json'))
    if extra:
        from 独立供件验证 import write_summary
        write_summary(v)
    for p in sorted((folder/'记录').glob('C_[LH]??/整程.json')):
        trials.append(row(v,p.parent.name))
    for path in sorted((folder/'记录').glob('C_[LH]??/求解中止.json')):
        t=path.parent.name;x=read(path);entry=read(path.parent/'登记.json');end=x['partial_end']
        assert x['registered']==sha(path.parent/'登记.json') and not x['complete']and x['from_tray']
        assert t not in {w['t']for w in trials}
        a=x['partial_peak']
        trials.append(dict(t=t,version=v,lab=entry['lab'],quality=entry['quality'],case=entry['case'],trajectory=x['trajectory'],
            controller=x['controller'],code=x['program'],motion=x['config'],grade=x['assessment'],reason=x['message'],
            passed=False,complete=False,hold=None,release=[],alerts=len(x['alerts']),gaps=None,end=end['depth_mm'],stop=end['stop_N'],
            pairs=end['loaded_pairs'],maxPairs=end['loaded_pairs'],peak=[r['levels'][0]for r in a],mean=[r['levels'][3]for r in a],
            duration=[r['above30_ms']for r in a],drives=[],forces=a,turns=[],review=None,movie=False,fixture=x['fixture'],
            wires=x['wire_count'],confirmed=sha(path),config=sha(path.parent/'登记.json'),partial=x['first_unfinished']))
    trials.sort(key=lambda r:(r['t'].startswith('C_H'),r['t']))
    assert trials and len({a['code']for a in trials})==len({a['controller']for a in trials})==1
    unique={a['quality']for a in trials}
    for item in unique:assert len({a['motion']for a in trials if a['quality']==item})==1
    source=HERE/'试验册.in'
    doc=dict(model=read(folder/'定版.json')['model'],version=v,rows=trials)
    data=json.dumps(doc,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    target=dest/'满针验证.html'
    target.write_text(source.read_text().replace('__TRIALS__',data))
    n=sum(q['complete']for q in trials)
    write(folder/'整程索引.json',dict(code=trials[0]['code'],controller=trials[0]['controller'],total=len(trials),complete=n,
        window3=sum(q['passed']for q in trials),checks={q['t']:q['confirmed']for q in trials},page=sha(target),generator=sha(Path(__file__)),source=sha(source)))
    print(v,n,'/',len(trials),target.name)
if __name__=='__main__':assert __debug__;create(sys.argv[1])
