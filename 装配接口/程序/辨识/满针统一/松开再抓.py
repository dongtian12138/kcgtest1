"""Unscored continuation of a modified regrasp from an unaltered hold
boundary. Replay at least to the previous open before accepting the test.
Drive code must have identical station layout and all seam rows must match."""
from 试段 import *
def run(v,t,parent,start,end,i,mode,last):
    p,g,o=paths(v,t)
    key=idname(t,start,end)
    kind='后继'if (D/v/'后继'/parent/key).exists() else '试段'
    case=D/v/kind/parent/key
    old=case/'记录';x=read(case/'登记.json')
    ev=O/v/kind/parent/(key+'.json');earlier=read(ev)
    if kind=='后继':
        assert earlier['registration']==sha(case/'登记.json')and not x['grade']and x['profile']['mode']==parent
        assert int(read(O/v/'试段'/parent/(idname(t,start-1,start+4)+'.json'))['plan']['reverse'])==0
    else:
        assert not earlier['score']and not x['scored']and x['program']['mode']==parent and not x['reverse']
        assert earlier['inputs']==sha(case/'登记.json')and earlier['plan']==x
    assert all(sha(old/k)==q['sha']for k,q in earlier['streams'].items())
    assert not any(float(a['command_deg'])<0 for a in lines(old/'trace.csv.policy')if a['record']=='turn'and int(a['index'])<i)
    original=old/f'trace.csv.rest_{i}';ctrl=Path(str(original)+'.ctrl')
    assert original.exists() and ctrl.exists()
    safety(D,308)
    lib=tool(v,mode)
    def layout(k):
        src=(D/v/'短测库'/k/'slice.cpp').read_text()
        return [src[src.index('    struct LastGrip {'):src.index('    } touch;')],
                src[src.index('    auto exchange='):src.index('    if(at>0 && table[at*COL]')]]
    assert layout(mode)==layout(parent)
    dest=D/v/'换位'/parent/mode/idname(t,i,last)
    assert not dest.exists() and i<last and i>=start
    d=dest/'记录';source=dest/t;d.mkdir(parents=True)
    inp={}
    for k,h in x['inputs'].items():
        if 'trajectory.csv.at_'in k:continue
        loc=source/k;loc.parent.mkdir(parents=True,exist_ok=True);loc.symlink_to(p/k);assert sha(loc)==h;inp[k]=h
    for suffix,path in [('',original),('.ctrl',ctrl)]:
        rel='finish/trajectory.csv.at_'+str(i)+suffix
        (source/rel).symlink_to(path);inp[rel]=sha(path)
    write(dest/'登记.json',dict(v=v,t=t,scored=False,previous=sha(ev),controls=read(lib.parent/'build.json'),source=inp,
                                      provenance=sha(Path(__file__)),begin=i,last=last))
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE='0')
    print('unscored after hold',parent,i,mode,flush=True)
    call(cmodel(v),source,d,i,lib)
    actions=lines(old/'trace.csv.forces')
    def until(num):return sum(int(a['steps']) for a in actions if 0<=int(a['index'])<num)
    first=until(i);seam=until(i+5)
    assert first<seam and all(any(int(q['index'])==k for q in actions)for k in range(i,i+5))
    w=raw(old/'trace.csv.guard',78)
    frame=int(w[0,0])-round(w[0,3]*7680)
    log={}
    for name,b,s in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        u=(frame+first)//s-frame//s;z=(frame+seam)//s-frame//s
        prior=raw(old/name,b);now=raw(d/name,b)
        assert len(now)>=z-u>0 and np.array_equal(prior[u:z].view('u8'),now[:z-u].view('u8')),name
        log[name]=dict(compared=z-u,sha=sha(d/name),count=len(now))
    b=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    a=lines(d/'trace.csv.forces');votes=lines(d/'trace.csv.regrasp');events=lines(d/'trace.csv.events')
    assert len(h)==len(b)==sum(int(q['steps'])for q in a if int(q['index'])>=0)
    ok=bool(any(int(y['release'])for y in votes)and a[-1]['index']=='-1'and int(a[-1]['steps'])==23040 and
        (h[-23040:,9:11]>0).all()and (h[-23040:,13]==128).all()and (h[-23040:,14]>0.).all()and not b[-23040:,[4,10,16,9,15,21]].any())
    z=dict(scored=False,source=sha(dest/'登记.json'),program=read(lib.parent/'build.json'),matched=log,events=events,
           votes=votes,inspect=ok,segments=blocks(d),peaks=b[:,[19,13,7]].max(0).tolist(),end=h[-1,16],max_seat=h[:,10].max())
    write((O/dest.relative_to(D)).with_suffix('.json'),z)
    print('matched',seam-first,'stop',z['max_seat'],'end',z['end'],'peak',np.round(z['peaks'],2),'alerts',len(events),'pilot',ok)
if __name__=='__main__':assert __debug__;run(*sys.argv[1:4],*map(int,sys.argv[4:7]),sys.argv[7],int(sys.argv[8]))
