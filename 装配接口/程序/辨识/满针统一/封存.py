"""Lossless on-machine storage, only for completed new full-pin experiments.
No grades, checkpoints, source, camera evidence, decisions or active processes
are altered. The stored transfer bytes are decoded and compared before unlink."""
from 公用 import *
import numpy as np,stat,fcntl,io
sys.path.insert(0,str(W/'管理'))
import 五组整程封存 as archive
from 存档复用 import decode
archive.widths['orbit.f64']=(42,8)
archive.widths['trace.csv.ticks']=(29,8)
# Unused by the extended hold. Whitelist exactly these completed
# per-contact diagnostics, never any of the eight matching streams,
# their solver inputs, orbit ledger or hold output.
completed_digits=frozenset('主试/digits.f32'+x for x in ('','.hand','.split','.contact'))
def trial(v,t,digits=False):
    assert len(v)<13 and v.startswith('P')and v[1:].isdigit()
    if t.startswith('C_H'):
        from 独立来料 import templates
        assert t in templates
    else:assert t.startswith('C_L')and t[3:].isdigit()and len(t)==5
    p,m,o=paths(v,t)
    doc=read(o/'整程.json')
    assert doc['version']==v and doc['trial']==t
    meta=read(o/'原生复核.json')
    assert meta['manifest']==sha(p/'manifest.json')
    assert meta['original_result']==sha(p/'result.json')==doc['record']
    assert sha(o/'指力.json')==doc['force_record'] and (o/'接触分解.json').exists()
    if digits:
        assert doc['steps']==read(o/'指力口径.json')['physical_steps']
        assert doc['original']==read(o/'实际装载.json')['grade']
        assert (o/'回放提取.json').exists()
        if doc['short_verified']:
            assert doc['outcome'] and doc['retained3']==23040 and (o/'撤手观测.json').exists()
        else:
            # The four digit files of a closed, explicitly unsuccessful
            # episode may also be archived. They are not clearance inputs.
            assert not doc['outcome'] and doc['original']=='INCOMPLETE'
    elif doc['short_verified']:assert (o/'保持60秒.json').exists()
    if (o/'回放提取.json').exists():
        assert (O/v/'帧核对/显示回读'/(t+'.json')).is_file()
    elif doc['outcome']:raise ValueError('display not checked')
    return p,m,o
def space(v,t,action,*where):
    assert action in ('pack','verify','restore','closed_digits','verify_digits','closed_motion','verify_motion')
    from 保持读取 import motion,required
    early=action in ('closed_motion','verify_motion')
    if early:action='pack' if action=='closed_motion' else 'verify'
    digits=action in ('closed_digits','verify_digits')
    if digits:action='pack'if action=='closed_digits' else 'verify'
    p,m,o=trial(v,t,digits or early);d=D/v
    if early:
        assert read(o/'整程.json')['short_verified'] and not(d/'延长'/t).exists()
        assert (o/'操作力量级.json').is_file() and (o/'同步力矩与力峰.json').is_file()
    folder=d/'存储'/t;folder.mkdir(parents=True,exist_ok=True)
    stem=folder/'清单.json'
    with (folder/'操作锁').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        catalog=read(stem)if stem.exists()else {}
        if early:assert completed_digits <= set(catalog)
        if action!='pack':
            if early:
                assert required<=set(catalog)
                # The timing reader compares all three meter stages
                # and bearing clocks before any new hold can be run.
                assert all((m/key).is_file()for key in
                   ('0.f64','1.f64','2.f64','bearing.f64','pressure.f64'))
                assert not (p/'orbit.json').exists() or (p/'orbit.f64').is_file()
            count=0
            for key,row in catalog.items():
                if digits and key not in completed_digits:continue
                if early and key not in motion:continue
                if where and not any(h in key for h in where):continue
                file=d/row['rel'];assert file.resolve()==file and file.is_relative_to(d)
                if action=='restore'and not file.exists():
                    assert shutil.disk_usage(file.parent).free-row['size']>305*2**30
                    tmp=file.with_name(file.name+'.recovery')
                    with tmp.open('xb')as f:decode(archive,row,f);f.flush();os.fsync(f.fileno())
                    assert sha(tmp)==row['sha'];os.chmod(tmp,row['mode']);os.utime(tmp,ns=(row['atime'],row['mtime']));tmp.rename(file)
                else:decode(archive,row)
                if file.is_file():assert sha(file)==row['sha']
                count+=1
            print(action,t,count,len(catalog));return
        assert not where
        objects=archive.candidates(d,t,False)
        # Keep seed inputs and the original tare accessible for independent
        # bounded checks. They are not used by another formal start.
        objects={k:f for k,f in objects.items() if not (k.startswith('主试/start/')or k.startswith('主试/pickup/')) and f.name!='trajectory.csv.ticks'}
        manifest=read(p/'manifest.json');stages=read(m/'summary.json')['stages']
        cont=d/'延长'/t
        hold={}
        if cont.exists() and not digits:
            assert (o/'保持60秒.json').exists()
            hold=read(O/v/'延长'/(t+'.json'))['streams']
            objects.update(archive.candidates(d,t,True))
        for prefix,w in [('主试',p),('延长',cont)]:
            if (w/'orbit.f64').exists():objects[prefix+'/orbit.f64']=w/'orbit.f64'
        if digits:
            objects={k:x for k,x in objects.items() if k in completed_digits}
            assert completed_digits <= set(objects)|set(catalog)
            assert all(x.parent==p and x.name.startswith('digits.f32') for x in objects.values())
        if early:
            objects={k:f for k,f in objects.items()if k in motion}
            assert required<=set(objects)|set(catalog)
            assert all(k.startswith('主试/') and f.is_relative_to(p)
                       and p/k.split('/',1)[1]==f for k,f in objects.items())
        restored=0
        for k,file in sorted(objects.items(),key=lambda y:-y[1].stat().st_size):
            assert file.resolve()==file and file.is_relative_to(d)and file.stat().st_uid==os.getuid()
            a=file.stat()
            if a.st_nlink!=1 or a.st_blocks*512<2**21:continue
            assert archive.closed(file)and shutil.disk_usage(file).free-a.st_size>303*2**30
            h=sha(file)
            if k.startswith('主试/'):assert h==manifest[k.split('/',1)[1]]
            if k.startswith('监测/')and file.name in ('0.f64','1.f64','2.f64'):
                assert h==stages[('transfer','entry','finish')[int(file.name[0])]]['file_sha256']
            if k.startswith('延长/')and file.name in hold:assert h==hold[file.name]['full']
            if k in catalog:
                row=catalog[k];assert row['sha']==h;gain=a.st_blocks*512
            else:
                tmp=folder/(k.replace('/','_')+'.zst')
                partial=tmp.with_suffix('.part');assert not tmp.exists()
                with partial.open('xb')as f,sp.Popen(['zstd','-q','-T1','-8','-c'],stdin=sp.PIPE,stdout=f)as z,file.open('rb')as r:
                    with z.stdin:got=archive.coded(r,z.stdin,file.name,False)
                    assert z.wait()==0 and got==(h,a.st_size);f.flush();os.fsync(f.fileno())
                gain=512*(a.st_blocks-partial.stat().st_blocks)
                if gain<=0:partial.unlink();continue
                partial.rename(tmp)
                row=dict(rel=file.relative_to(d).as_posix(),size=a.st_size,mode=stat.S_IMODE(a.st_mode),
                  method='diff-zstd',store=tmp.relative_to(archive.d).as_posix(),atime=a.st_atime_ns,mtime=a.st_mtime_ns,
                  sha=h,transform=file.name,packed=sha(tmp))
            decode(archive,row)
            assert file.stat().st_ino==a.st_ino and file.stat().st_mtime_ns==a.st_mtime_ns and archive.closed(file)and sha(file)==h
            catalog[k]=row;archive.save(stem,catalog);file.unlink();restored+=gain
        print(v,t,len(catalog),'save GiB',round(restored/2**30,3),'remaining',round(shutil.disk_usage(d).free/2**30,2))
def sample(v,t,key,width,fmt='<f8'):
    p,g,o=paths(v,t);group,item=key.split('/',1)
    path={'主试':p,'监测':g,'延长':D/v/'延长'/t}[group]/item
    if path.exists():return np.memmap(path,dtype=fmt,mode='r').reshape(-1,width)
    index=read(D/v/'存储'/t/'清单.json')
    h=io.BytesIO();decode(archive,index[key],h)
    return np.frombuffer(h.getbuffer(),fmt).reshape(-1,width)
if __name__=='__main__':assert __debug__;space(*sys.argv[1:])

def reference_rows(v,t,source,width,lo,hi):
    """Read a verified *diagnostic* range from a closed original archive.
    No write into the primary trial and no data from here enters a rollout."""
    p,g,_=paths(v,t)
    if source.is_file():
        return np.memmap(source,dtype='<f8',mode='r',shape=(source.stat().st_size//(8*width),width))[lo:hi]
    key=('主试/'+source.relative_to(p).as_posix())if source.is_relative_to(p)else('监测/'+source.relative_to(g).as_posix())
    full=read(D/v/'存储'/t/'清单.json')[key]
    assert D/v/full['rel']==source and full['size']%(width*8)==0 and 0<=lo<=hi
    start=lo*width*8;end=hi*width*8
    result=io.BytesIO()
    class Part:
        pos=0
        def write(self,block):
            i,j=self.pos,self.pos+len(block)
            if i<end and j>start:
                result.write(block[max(0,start-i):min(len(block),end-i)])
            self.pos=j
            return len(block)
    sink=Part()
    decode(archive,full,sink)
    assert sink.pos==full['size'] and result.tell()==max(0,min(end,sink.pos)-start)
    return np.frombuffer(result.getbuffer(),'<f8').reshape(-1,width)
