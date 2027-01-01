"""Unscored braking comparisons. Verify the mid-maneuver replay against
the original command branch. Do not stop evaluating on the last packet
of a positive turn, as load can rise at the start of the next action."""
from 重握传力核查 import *
from 起点与独立整程 import diff
def group(variant,offset,coast=False,check_motion=False):
    v='P74';t='C_L15';episode='同抓/bearing_transfer+observable_drive+interval_grip'
    base=D/v/'末段原位'/f'{t}_298'
    tag=variant+('_coast' if coast else '')+'_'+str(offset)
    x=base/tag;d=x/'记录'
    doc=(O/x.relative_to(D)).with_suffix('.json')
    test=read(doc);stub=read(x/'登记.json')
    assert not test['scored']and not stub['scored']and test['log']==sha(x/'登记.json')
    assert test['mode']==variant and test['step']==offset and test['base']=='interval_grip'
    assert test['parent']==stub['parent'] and test['length']==34560
    assert stub['j']==298 and stub.get('extra_coast',0)==int(coast)
    r=D/v/'同抓/bearing_transfer+observable_drive/interval_grip/C_L15_283_303'
    assert sha(r/'登记.json')==test['parent']
    assert sha(r/'记录/trace.csv.at_298')==test['station']
    if offset:
        ancestor=base/'interval_grip_0'
        seed=read((O/ancestor.relative_to(D)).with_suffix('.json'))
        assert seed['identical']and seed['station']==test['station']
        for suf in ('','.ctrl','.run'):
            name=f'trace.csv.dynamic_{offset}'+suf
            assert seed['states'][name]==sha(ancestor/'记录'/name)
    if variant=='interval_grip':
        assert test['identical']and test['recorded']==34560-offset
    else:assert read(O/base.relative_to(D)/f'interval_grip_{offset}.json')['identical']
    replay={}
    if check_motion:
        start=D/v/episode/variant/'C_L15_298_303'
        registered=read(start/'登记.json');earlier=start/'记录'
        assert not registered['scored']and registered['program']==stub['program']['base']
    for name,width,hop in sources:
        data=raw(d/name,width);a=test['streams'][name]
        assert a['digest']==sha(d/name) and len(data)==a['available']
        if check_motion:
            other=pilot(v,earlier/name,width)
            if hop==1:i=offset
            else:i=int(np.searchsorted(other[:,0],data[0,0]))
            n=diff(data,other[i:])
            assert n==len(data)>0,(variant,name,n,len(data))
            replay[name]=dict(rows=n,at=i,sha=a['digest'])
    hand=raw(d/'2.f64',22);signal=raw(d/'trace.csv.sensing',14)
    guard=raw(d/'trace.csv.guard',78)
    assert len(hand)==test['recorded']and np.array_equal(guard[:,:2],signal[:,:2])
    motion=signal[signal[:,1]==298]
    zero=float(lines(d/'trace.csv.lock')[0]['open_Nm'])
    filtered=motion[:,3]-zero
    assert len(filtered)>=12
    ma=np.convolve(filtered,np.ones(12)/12.,'valid')
    alarm=[e for e in lines(d/'trace.csv.events') if int(e['event'])>0]
    if check_motion:
        lines_after=lines(earlier/'trace.csv.events')
        follow=[x for x in lines_after if int(x['event'])>0]
    # Low-pass mean over the recorded turn suffix only, kept separate
    # from the live qualification. No inference of a score or clearance.
    n298=sum(int(a['steps'])for a in lines(d/'trace.csv.forces')if int(a['index'])==298)
    assert n298<=len(hand)
    result=dict(variant=variant,offset=offset,from_case=t,assessment_sha=sha(doc),program=stub['program']['base']['program'],
        whole_turn_overlap=replay,turn_only=not coast,recorded=test['recorded'],seconds=test['seconds'],
        first_contact_change=test['streams']['2.f64']['same'],peak_filtered_12_in_suffix_Nm=float(ma.max()),
        timing_n=len(motion),last_index=int(guard[-1,1]),peak_risk_N=test['peak_risk'],peak_resultant_N=test['peak_N'],
        positive_alerts=alarm,shoulder_final_N=test['stop_N'])
    if check_motion:result['alerts_after_full_activation']=follow
    return result

def main(other):
    items=[group('interval_grip',i) for i in (0,24960,28800)]
    items+=[group('approach_slow',28800),group('lateral_release',24960,False,True),group('torque_yield',28800,True)]
    for mode in other:
        assert mode.isidentifier()
        full=(O/'P74/同抓/bearing_transfer+observable_drive+interval_grip'/mode/'C_L15_298_303.json').is_file()
        items.append(group(mode,24960,True,full))
    for x in items:
        print(x['variant'],x['offset'],x['recorded'],round(x['peak_filtered_12_in_suffix_Nm'],5),
              round(max(x['peak_risk_N']),3),[q['index'] for q in x.get('alerts_after_full_activation',x['positive_alerts'])],
              len(x['whole_turn_overlap']))
    write(O/'P75/末段同起点.json',dict(source=sha(Path(__file__)),trials=items,scored=False,
      operator='trajectory window only',comparison='each window checked against independent sensor and force recordings'))
if __name__=='__main__':assert __debug__;main(sys.argv[1:])
