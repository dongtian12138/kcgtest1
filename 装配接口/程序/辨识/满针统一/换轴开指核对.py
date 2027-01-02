"""Re-evaluate the same chronological opening actions with the same CAD
and conditional interval bounds. Keep local tests separate from tray runs."""
from 轴系接触复读 import *
def run(t,first,last):
    root,h=loc(t,first,last);d=buffer(root);a=read(h)
    assert a['prototype']==sha(root/'登记.json')and a['scored']is False
    assert a['registered']['policy']['control']==spec('P78')['assembly']['finish/cable_view.py']
    p,g,o=paths(a['registered']['base'],t)
    before=read(o/'整程.json')
    assert a['registered']['parent']==sha(o/'登记.json')
    assert a['signals']['trace.csv.poses']['sha']==sha(d/'trace.csv.poses')
    assert a['signals']['2.f64']['sha']==sha(d/'2.f64')
    ref={int(r['index']):int(r['act']) for r in lines(p/'finish/trajectory.csv.forces')}
    pos=raw(d/'trace.csv.poses',31);hand=raw(d/'2.f64',22)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(model);load(model,data,p)
    rows={r['j']:r for r in a['stage']}
    change=a['first_change']
    true_packet=a['signals']['trace.csv.poses']['same']
    assert change and change['mode']==3 and change['begin']<=true_packet<change['end']
    force=a['signals']['2.f64']['same']
    assert force>true_packet and not hand[true_packet:force,[4,10,16]].any()
    windows=[]
    for rec in sorted(o.glob('换抓法兰-*.json')):
        v=read(rec);i,j=v['start'],v['stop']
        if i not in rows or j not in rows:continue
        assert v['origin']==sha(o/'整程.json') and not v['score']
        assert all(r in rows and rows[r]['mode']==ref[r]for r in range(i,j+1))
        left=rows[i]['begin']-1;right=min(len(pos),rows[j]['end']+1)
        assert left>=0 and right>left and np.max(abs(np.diff(pos[left:right,0])-1/7680.))<1.e-9
        x=pos[left:right,1:]
        A,n,parts=distance(model,data,x)
        box=bounded(model,data,x,A[:,:,0])
        windows.append(dict(start=i,end=j,original=sha(rec),earlier_n=v['frame_count'],later_n=len(x),
              earlier_min_mm=min(v['sample_mm']),earlier_box_bound_mm=min(v['interval_enclosure']['min_lower_bound_mm']),
              later_min_mm=min(A[:,:,0].min(0).tolist()),later_box_bound_mm=min(box['min_lower_bound_mm']),
              later_box=box,saturated_at_mm=1.,fixture_N=float(hand[left:right,[9,15,21]].max()),
              tests=n,finger_components=parts,plate_components=256,
              previous_result=before['original'],last_neighbor=bool(right>rows[j]['end'])))
    assert windows
    record=dict(t=t,pilot=sha(h),explicitly_ungraded=True,reader=sha(Path(__file__)),rotation_j=change['j'],
                free_change_steps=force-true_packet,observed_flange_windows=windows,
                mesh=sha(HERE/'有限面间隙.hpp'),sweep=sha(HERE/'步间界限.py'),driver=sha(HERE/'法兰间距.py'))
    write(h.with_name(h.stem+'-开指.json'),record)
    for r in windows:print(t,r['start'],r['later_n'],r['earlier_box_bound_mm'],r['later_box_bound_mm'],r['fixture_N'])
if __name__=='__main__':assert __debug__;run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
