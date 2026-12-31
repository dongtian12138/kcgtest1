"""Check the temporal order and expiry of evidence for a fresh regrasp.
Only a positive first decision followed by a *later* measured regrip can
be used. A decision after an old proof never joins that proof retroactively."""
def trace(votes,signals):
    def need(cond,label):
        if not cond:raise ValueError(label)
    need(len(votes)==len(signals),'missing opening')
    previous=None;renew=None;permitted=None;last=-1;events=[];cause=None
    for seq,(x,y) in enumerate(zip(votes,signals,strict=True)):
        j,t=int(x['open']),int(x['turn'])
        need(j==int(y['open']) and j==t+5 and j>last and permitted is None,'order')
        need(x['repeat']==y['repeated']and x['release']==y['permit'] and x['valid']==y['reliable'] and x['work']==y['work'],'mismatch')
        need(x['views']in ('-2','0','1') and (y['clear']=='0' or x['views']=='0'),'image')
        events.append([j,x['views'],y['clear'],y['reacquire'],x['release']])
        clean=(x['valid']==x['balanced']=='1' and x['ambiguous']==y['alarm']=='0')
        if x['original']=='1':need(clean,'false braked decision')
        if previous is not None:
            need(x['repeat']=='1' and int(previous['turn'])+15==t,'skipped verification')
        if x['repeat']=='1':
            need(previous is not None and t==int(previous['turn'])+15 and previous['original']=='1','unordered')
            need(previous['views']!='0' and previous['repeat']=='0','invalid first decision')
        if y['reacquire']=='1':
            need(renew is None and x['repeat']=='1'and clean and x['release']=='0','unsubstantiated reset')
            if y['clear']=='1':
                need(x['work']=='1','missing gap recovery work')
                cause='two measured gaps'
            else:
                need(x['original']==x['work']=='0'and x['views']=='1','incomplete work reset')
                cause='unloaded without qualified work'
            renew=j;previous=None
        elif x['release']=='1':
            need(x['repeat']==x['work']==x['views']=='1'and clean,'invalid release')
            permitted=dict(first=int(previous['open']),second=j)
        else:
            if x['repeat']=='1':need(seq==len(votes)-1,'continued unconfirmed grip')
            previous=x if x['original']=='1'and x['views']!='0'and x['repeat']=='0' else None
        last=j
    return dict(canceled_at=renew,permitted=permitted,events=events,cause=cause)
def tests():
    import copy
    def entry(t,ok,repeat,release,work,renew,clear=0):
        o=str(t+5)
        return (dict(open=o,turn=str(t),original=str(ok),repeat=str(repeat),release=str(release),work=str(work),
                     views='0'if clear else ('1'if repeat else '-2'),valid='1',balanced='1',ambiguous='0'),
                dict(open=o,repeated=str(repeat),permit=str(release),work=str(work),reacquire=str(renew),clear=str(clear),alarm='0',reliable='1'))
    def use(rows):return trace(*map(list,zip(*rows)))
    a=[entry(13,1,0,0,0,0),entry(28,0,1,0,0,1),entry(43,1,0,0,0,0),entry(58,0,1,1,1,0)]
    assert use(a)['permitted']==dict(first=48,second=63)
    gap=copy.deepcopy(a);gap[1]=entry(28,0,1,0,1,1,1)
    assert use(gap)['permitted']==use(a)['permitted']
    veto=entry(28,1,0,0,1,0,1)
    assert use([veto]+a[-2:])['permitted']==dict(first=48,second=63)
    bad=[[veto,entry(43,0,1,1,1,0)],a[:2]+a[-1:],a[:-1]+[entry(58,0,1,0,0,1)],a[:2]+[entry(43,1,1,1,1,0)],
         [entry(13,0,0,0,1,0),entry(28,1,1,1,1,0)]]
    bad.extend([[a[0],entry(28,0,1,0,0,0),*a[2:]],
                [a[0],entry(28,0,0,0,1,0),*a[2:]],
                [a[0],entry(43,0,1,1,1,0)]])
    for i,field,val in [(0,'views','0'),(0,'balanced','0'),(0,'ambiguous','1'),(1,'alarm','1'),(1,'permit','0')]:
        x=copy.deepcopy(a);x[-1][i][field]=val;bad.append(x)
    for b in bad:
        try:use(b)
        except ValueError:continue
        raise AssertionError('accepted stale or inconsistent vote')
    print('ordered positive cases 3, counterexamples rejected',len(bad))
if __name__=='__main__':assert __debug__;tests()
