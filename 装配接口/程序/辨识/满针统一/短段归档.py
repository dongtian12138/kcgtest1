"""Verified reversible storage of specified closed high-rate pilot logs.
Leave all station checkpoints, comparison evidence and input files intact.
Use 'restore VERSION [mode...]' before a downstream branch needs a raw stream."""
from 封存 import *
from 短段复用 import unpack as restore_stream
allowed={'2.f64','pressure.f64','thread.f64','digits.f32','digits.f32.hand','digits.f32.split','digits.f32.contact','bearing.f64',
    'trace.csv.mesh','trace.csv.poses','trace.csv.guard','trace.csv.allocation','trace.csv.sensing','loom.f64','separation.f64',
    'trace.csv','trace.csv.ticks','trace.csv.bridge','orbit.f64','trace.csv.side'}
def find(v,modes):
    assert v.startswith('P')and v[1:].isdigit()
    for cat in ('试段','同抓'):
        for x in (O/v/cat).glob(('*/*/'if cat=='同抓'else'*/')+'C_[LH]??_*.json'):
            if modes and x.parent.name not in modes:continue
            z=read(x)
            if not ('streams'in z or 'grips'in z):continue
            old=D/x.relative_to(O).with_suffix('')/'记录'
            if not (old/'receipt.json').exists():continue
            assert old.resolve()==old and (old/'run.json').exists()and not read(old/'run.json')['warnings']
            r=read(old/'receipt.json')
            assert not r['scored']and r['registration']==sha(old.parent/'登记.json')
            if 'streams'in z:assert z['inputs']==r['registration'] and not z['score']
            else:assert z['receipt']==sha(old/'receipt.json')and not z['scored']
            for name in sorted(allowed):
                f=old/name
                if f.exists() and f.stat().st_blocks*512>2**20:
                    assert not f.is_symlink()and f.resolve()==f
                    if name in z.get('streams',{}):assert sha(f)==z['streams'][name]['sha']
                    yield f

    # A complete acquisition can be followed by a rejected contact
    # input. No native grade or completed-trial report exists in this
    # situation. Verify each partial stream against the separate audit.
    if '初握中止' in modes:
        for report in (O/v/'初握核对').glob('*.json'):
            audit=read(report)
            if audit['complete']:continue
            mode=audit['mode']
            assert audit['unfinished']>0 and not audit['scored'] and mode.isidentifier()
            assert report.stem.startswith(mode+'-')
            name=report.stem[len(mode)+1:]
            run=D/v/'试段'/mode/name
            ledger=run/'记录'
            assert ledger.resolve()==ledger and run.parent.parent==D/v/'试段'
            reg=read(run/'登记.json')
            assert not reg['scored'] and not reg['from_tray'] and reg['mode']==mode and reg['parent']==v
            assert sha(run/'登记.json')==audit['registration']==read(ledger/'receipt.json')['registration']
            assert sha(ledger/'receipt.json')==audit['receipt'] and not (O/v/'试段'/mode/(name+'.json')).is_file()
            result=read(ledger/'run.json')
            assert result['code']<0 and not result['warnings'] and result['decision']==audit['reason']
            for filename in sorted(allowed):
                f=ledger/filename
                if f.exists()and f.stat().st_blocks*512>2**20:
                    assert f.resolve()==f and not f.is_symlink()
                    if filename in audit['prefix']:assert sha(f)==audit['prefix'][filename]['sha']
                    yield f

    if '同抓中止' in modes:
        for report in (O/v/'同抓中止').glob('*.json'):
            doc=read(report);run=D/v/doc['location'];d=run/'记录'
            assert d.resolve()==d and d.is_relative_to(D/v/'同抓') and not doc['complete']
            assert doc['version']==v and doc['unmatched_phase_rows']>0 and not doc['scored']
            assert sha(d/'receipt.json')==doc['receipt'] and sha(run/'登记.json')==doc['registration']
            assert not read(run/'登记.json')['scored'] and not read(d/'receipt.json')['scored']
            summary=read(d/'run.json')
            assert summary['code']<0 and not summary['warnings'] and summary['decision']==doc['message']
            for filename in sorted(allowed):
                f=d/filename
                if f.exists() and f.stat().st_blocks*512>2**20:
                    assert f.resolve()==f and not f.is_symlink()
                    if filename in doc['raw']:assert sha(f)==doc['raw'][filename]['sha']
                    yield f
    # Extra ungraded branches have two-sided seam checks in lieu of
    # receipt.json. Only pack a named, closed, audited output. Preserve
    # every activation point, optical decision, event and source artifact.
    for cat,pattern,link,field in [('后继','*/*','registration','streams'),('换位','*/*/*','source','matched'),('卸载段','*/*/*/*','config','comparison')]:
        for report in (O/v/cat).glob(pattern+'.json'):
            if not report.stem.startswith('C_L')or (modes and report.parent.name not in modes):continue
            doc=read(report)
            assert doc.get('scored')==False or doc.get('tag')=='unscored'
            run=D/report.relative_to(O).with_suffix('')
            ledger=run/'记录'
            assert sha(run/'登记.json')==doc[link] and ledger.resolve()==ledger
            assert not read(ledger/'run.json')['warnings'] and len(doc[field])==6
            for name in sorted(allowed):
                f=ledger/name
                if f.is_file()and f.stat().st_blocks*512>2**20:
                    assert not f.is_symlink()and f.resolve()==f
                    if name in doc[field]:assert sha(f)==doc[field][name]['sha']
                    yield f

    # Explicitly named, finished timing and handover diagnostics. Their
    # evaluation reports live under the original frozen control version.
    for gen,cat,info,dig,token in [
       ('P52','临界复算','streams','actual','registration'),
       ('P52','临界后段','identical','hash','trial'),
       ('P52','后段延迟','streams','digest','stage'),
       ('P54','交接探针','checks','stamp','paper')]:
        if gen!=v or cat not in modes:continue
        for branch in (D/v/cat).glob('*/*/记录'):
            ref=O/'P54'/branch.parent.relative_to(D/v).with_suffix('.json')
            if not ref.is_file()or not (branch/'run.json').is_file():continue
            doc=read(ref)
            assert not doc['scored'] and doc[token]==sha(branch.parent/'登记.json')
            assert not read(branch/'run.json')['warnings'] and len(doc[info])==6
            names=allowed|({'trace.csv.side'}if cat=='交接探针'else set())
            for name in sorted(names):
                f=branch/name
                if f.is_file()and f.stat().st_blocks*512>2**20:
                    assert f.resolve()==f and not f.is_symlink()
                    if name in doc[info]:assert sha(f)==doc[info][name][dig]
                    if name=='trace.csv.side':assert sha(f)==doc['record']
                    yield f

    # Closed continuations on the exact same control snapshot.
    # Keep station checkpoints, release logs and their provenance.
    for cat,field in [('跨抓','channels'),('接续试段','streams')]:
        selected={x.split('/')[1]for x in modes if x.startswith(cat+'/') and x.count('/')==1}
        if cat not in modes and not selected:continue
        for report in sorted((O/v/cat).glob('*/*.json')):
            if selected and report.parent.name not in selected:continue
            folder=D/report.relative_to(O).with_suffix('')
            log=folder/'记录'
            e=read(report)
            assert e['scored']==False and sha(folder/'登记.json')==e['registration']
            assert not read(log/'run.json')['warnings'] and len(e[field])==6
            for name in sorted(allowed):
                q=log/name
                if q.is_file() and q.stat().st_blocks*512>2**20:
                    assert q.resolve()==q and q.parent.is_relative_to(D/v) and not q.is_symlink()
                    if name in e[field]:assert sha(q)==e[field][name]['sha']
                    yield q

    # Only secondary, closed diagnostic streams of explicitly named
    # earlier controllers. No files in a live or graded trajectory.
    for cat in ('瞬态','邻握','抵肩窗口','测功节奏','旋进快窗'):
        subset={z.split('/')[1]for z in modes if z.startswith(cat+'/')and z.count('/')==1}
        if cat not in modes and not subset:continue
        for report in sorted((O/v/cat).glob('*.json'if cat=='邻握'else '*/*.json')):
            if subset and report.parent.name not in subset:continue
            f=D/report.relative_to(O).with_suffix('')
            d=f/'记录'
            if not (d/'run.json').is_file():continue
            x=read(report)
            assert not read(d/'run.json')['warnings'] and d.resolve()==d
            if cat=='瞬态':proof,keys,signals,digest='scored','registration','physical','test'
            if cat=='邻握':proof,keys,signals,digest='scored','record','streams','test'
            if cat=='抵肩窗口':
                if x.get('uninterrupted'):proof,keys,signals,digest='score','prior','streams','sha'
                else:proof,keys,signals,digest='graded','record','streams','raw'
            if cat=='测功节奏':proof,keys,signals,digest='scored','source','channels','stamp'
            if cat=='旋进快窗':proof,keys,signals,digest='scored','registration','signals','sha'
            assert not x[proof] and x[keys]==sha(f/'登记.json') and len(x[signals])==6
            for name in sorted(allowed):
                item=d/name
                if item.is_file() and item.stat().st_blocks*512>2**20:
                    assert item.resolve()==item and not item.is_symlink()
                    if name in x[signals]:assert sha(item)==x[signals][name][digest]
                    yield item

def execute(op,v,*modes):
    assert v.startswith('P')and v[1:].isdigit()and op in ('pack','restore','verify')
    folder=D/v/'试段存储';folder.mkdir(exist_ok=True)
    table=folder/'清单.json'
    with (folder/'操作锁').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        doc=read(table)if table.exists()else{}
        if op=='pack':
            assert modes
            for f in sorted(find(v,()if modes==('*',)else modes),key=lambda f:-f.stat().st_size):
                base=f.relative_to(D/v).as_posix();a=f.stat()
                assert stat.S_ISREG(a.st_mode)and a.st_uid==os.getuid()
                if a.st_nlink!=1 or not archive.closed(f):continue
                assert shutil.disk_usage(D).free-a.st_size>304*2**30
                h=sha(f);target=folder/(h+'.zst')
                row=dict(transform=f.name,sha=h,method='diff-zstd',mode=stat.S_IMODE(a.st_mode),
                    mtime=a.st_mtime_ns,atime=a.st_atime_ns,size=a.st_size,store=target.relative_to(archive.d).as_posix())
                if not target.exists():
                    tmp=target.with_suffix('.partial')
                    with tmp.open('xb')as out,sp.Popen(['zstd','-q','-T1','-6','-c'],stdin=sp.PIPE,stdout=out)as proc,f.open('rb')as stream:
                        with proc.stdin:pair=archive.coded(stream,proc.stdin,f.name,False)
                        assert proc.wait()==0 and pair==(h,a.st_size)
                        out.flush();os.fsync(out.fileno())
                    if tmp.stat().st_blocks>=a.st_blocks:tmp.unlink();continue
                    tmp.rename(target)
                row['packed']=sha(target)
                if base in doc:assert doc[base]['sha']==h and doc[base]['packed']==row['packed']
                restore_stream(row)
                c=f.stat()
                assert a.st_ino==c.st_ino and c.st_nlink==1 and c.st_mtime_ns==a.st_mtime_ns and archive.closed(f)and sha(f)==h
                doc[base]=row;archive.save(table,doc);f.unlink()
                if len(doc)%50==0:print(v,len(doc),'archived',round(shutil.disk_usage(D).free/2**30,2),flush=True)
        else:
            for base,row in doc.items():
                f=D/v/base
                if modes and f.parents[2].name not in modes and Path(base).parts[0]not in modes and '/'.join(Path(base).parts[:2])not in modes:continue
                assert f.resolve()==f and f.is_relative_to(D/v) and f.parent.name=='记录'and f.name in allowed
                if op=='verify':restore_stream(row);continue
                if f.exists():assert sha(f)==row['sha'];continue
                assert shutil.disk_usage(D).free-row['size']>305*2**30
                temp=f.with_name(f.name+'.restore')
                with temp.open('xb')as h:restore_stream(row,h);h.flush();os.fsync(h.fileno())
                assert sha(temp)==row['sha']
                os.chmod(temp,row['mode']);os.utime(temp,ns=(row['atime'],row['mtime']));temp.rename(f)
        print(op,v,len(doc),'free GiB',round(shutil.disk_usage(D).free/2**30,3))
if __name__=='__main__':assert __debug__;execute(*sys.argv[1:])
