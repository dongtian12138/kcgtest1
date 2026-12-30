"""Associate each exposure with exactly one opening phase and decision.
Works on saved data only, independently of MuJoCo and the controller."""
def associate(captures,decisions,commands,historical=False):
    if not captures:raise ValueError('exposures missing')
    def unique(rows,key):
        result={}
        for row in rows:
            num=int(row[key])
            if num in result:raise ValueError('ambiguous index '+str(num))
            result[num]=row
        return result
    shots=unique(captures,'read');gates=unique(decisions,'open')
    times=unique([q for q in commands if int(q['index']) in shots],'index')
    if list(shots)!=sorted(shots)or set(shots)!=set(times)or set(shots)-set(gates):
        raise ValueError('exposure order, open command or decision missing')
    if not historical:
        if any(int(q['views'])not in (-2,0,1) for q in decisions):
            raise ValueError('optical error status')
        if {j for j,q in gates.items()if int(q['views'])in (0,1)}!=set(shots):
            raise ValueError('exposure and decision sets differ')
        if any(int(q['release'])and int(q['views'])!=1 for q in decisions):
            raise ValueError('release without both views')
        permitted=[j for j,q in gates.items()if int(q['release'])]
        if permitted and permitted!=[max(shots)]:raise ValueError('release must be unique and final')
    bound=[]
    for j,shot in shots.items():
        lag=float(times[j]['t1'])-float(shot['clock'])
        if not .5-1e-7<=lag<=.5+(1/240 if historical else 0.)+1e-7:
            raise ValueError('wrong exposure clock')
        if not historical and shot['compatible']!=(int(gates[j]['views'])==1):
            raise ValueError('camera result does not match decision')
        bound.append(dict(shot,decision=gates[j],elapsed_before_decision_s=lag))
    return bound

def self_test():
    captures=[dict(read=123,clock=3.,compatible=False),dict(read=138,clock=11.,compatible=True)]
    gates=[dict(open='108',views='-2',release='0'),dict(open='123',views='0',release='0'),dict(open='138',views='1',release='1')]
    times=[dict(index=123,t1=3.5),dict(index=138,t1=11.5)]
    assert [q['read']for q in associate(captures,gates,times)]==[123,138]
    assert associate(captures[:1],gates[:2],times)[0]['compatible']==False
    bad=[
        (captures[::-1],gates,times),(captures[1:],gates,times),
        (captures*2,gates,times),(captures,gates+gates[-1:],times),
        (captures,gates[:2]+[dict(gates[-1],views='-2')],times),
        (captures,gates[:2]+[dict(gates[-1],views='-1')],times),
        (captures,gates[:2]+[dict(gates[-1],views='0')],times),
        (captures,gates,[times[0],dict(times[1],t1=11.51)]),
        (captures,[gates[0],dict(gates[1],release='1'),gates[-1]],times),
        ([],gates,times),(captures,gates,times[:1])]
    for t in bad:
        try:associate(*t)
        except ValueError:continue
        raise ValueError('malformed input passed')
    print('camera association verified, rejected',len(bad),'invalid fixtures')
if __name__=='__main__':self_test()
