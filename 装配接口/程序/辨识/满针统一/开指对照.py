"""Read-only checks of the complete partial opening, including its two
endpoints. The remainder of a longer trial need not be finished. All
conclusions restricted to an already written, registered action."""
from 开指下沉 import *
from 法兰间距 import mj,load,distance
from 步间界限 import bounded
from 起点与独立整程 import diff
def action(v,folder,j):
    d=D/v/folder/'记录';register=read(d.parent/'登记.json')
    assert not register['scored']
    rows=lines(d/'trace.csv.forces')
    rec=next(r for r in rows if int(r['index'])==j)
    assert int(rec['act'])==2
    lo=sum(int(r['steps'])for r in rows if 0<=int(r['index'])<j);hi=lo+int(rec['steps'])
    assert lo>=1 and hi-lo==7680
    q=get(v,d/'trace.csv.poses',31)[lo-1:hi]
    b=get(v,d/'2.f64',22)[lo:hi]
    g=get(v,d/'trace.csv.guard',78)
    assert len(q)==7681 and len(b)==7680 and abs(q[0,0]-float(rec['t0']))<1.e-6
    assert np.max(abs(b[:,0]-q[1:,0]))<1.e-7
    target=readback(g,j)
    hits=(b[:,[16,10,4]]>0.).any(1)
    marks=np.flatnonzero(hits)
    m=cmodel(v);sys.path[:0]=[str(m/'finish'),str(m)]
    from clear import transforms,check_shell,roster
    p=paths(v,'C_L19')[0];arm=read(p/'pickup/parameters.json')
    linkset=tuple(roster.index(k)for k in ('f1Link3','f2Link2','f3Link3'))
    features=check_shell(transforms(q),arm,q[:,0],scope=linkset,resolution=.005)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));state=mj.MjData(model);load(model,state,p)
    R,count,pieces=distance(model,state,q[:,1:])
    bound=bounded(model,state,q[:,1:],R[:,:,0])
    physical_mm=R[:,:,0].min(axis=0)
    observation=dict(version=v,source=folder,register=sha(d.parent/'登记.json'),prior=register.get('source_mode'),
        frames=hashlib.sha256(q).hexdigest(),force=hashlib.sha256(b).hexdigest(),
        open=rec,encoder=target,peak_forces=b[:,[19,13,7]].max(0).tolist(),
        fixture=int((b[:,[21,15,9]]>0).any(1).sum()),last_hand_s=float((marks[-1]+1)/7680)if len(marks)else None,
        body_shift_mm=float(rec['depth1'])-float(rec['depth0']),finite_mm=physical_mm.tolist(),
        bounds=bound,centred_fcl=features,reader=sha(Path(__file__)))
    print(v,folder.split('/')[2],target['max_drop_mm'],np.round(physical_mm,5),round(min(a['lower_mm']for a in features.values()),4),
           np.round(bound['min_lower_bound_mm'],5),observation['body_shift_mm'])
    return observation
def audit_group(v,parent,variants):
    t='C_L19';s=f'试段/{parent}/C_L19_178_'+('198'if v=='P69'else'183')
    base=D/v/s/'记录';before=action(v,s,181)
    group=[before]
    for mode,end in variants:
        path=f'同抓/{parent}/{mode}/{t}_179_{end}'
        a=D/v/path/'记录';cfg=read(a.parent/'登记.json')
        for u in ('','.ctrl'):
            assert cfg['signals']['finish/trajectory.csv.at_179'+u]==sha(base/('trace.csv.rest_179'+u))
        n=sum(int(r['steps'])for r in lines(base/'trace.csv.forces')if int(r['index'])==178)
        pre=sum(int(r['steps'])for r in lines(base/'trace.csv.forces')if 179<=int(r['index'])<=180)
        for f,w in [('2.f64',22),('trace.csv.poses',31),('thread.f64',18)]:
            y=get(v,base/f,w)[n:n+pre];z=get(v,a/f,w)[:pre]
            assert diff(y,z)==pre
        group.append(action(v,path,181))
    doc=dict(v=v,scored=False,steps_per_release=7680,source=sha(Path(__file__)),grips=group)
    write(O/'P70'/('张指间隙-'+v+'.json'),json.loads(json.dumps(doc,allow_nan=False,default=lambda x:x.item())))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='P69':audit_group('P69','overlap_shear',[('catch_open',183),('opening_arc',183),('share_lift',183)])
    elif sys.argv[1]=='P70':audit_group('P70','exact',[('share_lift',228)])
    else:raise ValueError()
