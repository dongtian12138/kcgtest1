"""External audit of the renewal ledger, using only recorded decisions.
An attempted or rejected exposure cannot be borrowed by another action.
The threshold, response and final grade are not modified here."""
def trace(votes,signals):
    if len(votes)!=len(signals):raise ValueError('missing decision')
    last=-1;renew=None;epoch=[];granted=None;history=[]
    for q,g in zip(votes,signals,strict=True):
        j=int(q['open']);t=int(q['turn'])
        if j<=last or int(g['open'])!=j or j!=t+5:raise ValueError('action association')
        if g['permit']!=q['release']or g['repeated']!=q['repeat']:raise ValueError('release ledger disagreement')
        if granted is not None:raise ValueError('continued after withdrawal')
        if g['clear']=='1'and q['views']!='0':raise ValueError('contradictory positive gap')
        if g['reacquire']=='1':
            if renew is not None:raise ValueError('more than one renewal')
            if not all(g[k]=='1'for k in ['repeated','clear','reliable','work'])or g['alarm']!='0':
                raise ValueError('unsubstantiated correction')
            if q['release']!='0' or q['balanced']!='1'or q['ambiguous']!='0':raise ValueError('invalid reset')
            renew=j
        if q['views']=='0':
            if q['release']!='0':raise ValueError('optical veto violated')
            epoch=[]
        elif q['release']=='1':
            if not epoch or int(epoch[-1]['turn'])+15!=t:raise ValueError('stale witness')
            earlier=epoch[-1]
            if earlier['repeat']!='0' or earlier['views']=='0':raise ValueError('earlier witness invalid')
            if not all(q[k]=='1'for k in ['repeat','valid','balanced','work','views']):raise ValueError('incomplete verification')
            if not (earlier['original']=='1'or (earlier['work']=='1'and q['original']=='1')):raise ValueError('missing acceptance')
            if not all(earlier[k]=='1' for k in ['valid','balanced'])or q['ambiguous']!='0' or g['alarm']!='0':raise ValueError('unsupported')
            granted=dict(first=int(earlier['open']),second=j)
        else:epoch.append(q)
        history.append((j,q['views'],g['clear'],g['reacquire'],q['release']))
        last=j
    return dict(canceled_at=renew,permitted=granted,events=history)
def tests():
    def packet(n,raw,again,work,seen,yes,clear,renew):
        q=dict(open=str(n+5),turn=str(n),original=str(raw),repeat=str(again),work=str(work),views=str(seen),
               release=str(yes),ambiguous='0',valid='1',balanced='1')
        g=dict(open=q['open'],permit=q['release'],clear=str(clear),repeated=q['repeat'],reacquire=str(renew),reliable='1',alarm='0',work=q['work'])
        return q,g
    p=[packet(208,1,0,0,-2,0,0,0),packet(223,0,1,1,0,0,1,1),
       packet(238,1,0,0,-2,0,0,0),packet(253,0,1,1,1,1,0,0)]
    def apply(a):return trace(*map(list,zip(*a)))
    assert apply(p)['permitted']==dict(first=243,second=258)
    assert not apply(p[:2])['permitted']
    assert apply([packet(118,0,0,1,-2,0,0,0),packet(133,1,1,1,1,1,0,0)])['permitted']
    for r in [p[0:2]+p[3:],p+p[-1:],p[:2]+[packet(238,1,1,1,1,1,0,0)],p[:3]+[packet(253,0,1,1,0,1,1,0)],
              [packet(118,0,0,1,-2,0,0,0),packet(133,0,0,1,0,0,1,0),packet(148,1,1,1,1,1,0,0)]]:
        try:apply(r)
        except ValueError:continue
        raise AssertionError('stale decision accepted')
if __name__=='__main__':tests()
