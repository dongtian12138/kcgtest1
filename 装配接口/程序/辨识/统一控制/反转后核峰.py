"""Same fixed inputs and peak test as 中止段核峰, with the archived
past direction restored from the command log. No change to V10."""
import inspect,sys
from pathlib import Path
import 中止段核峰 as original
from 脱卡步长 import restore_history
from 比对实参 import read,sha,report,write
def run(U,v,t):
    code=inspect.getsource(original.audit)
    key="    assert not any(q['request_support']=='1' or q['reverse_count']!='0' for q in z['qualification']if int(q['turn'])==turn-15)"
    assert code.count(key)==1
    code=code.replace(key,"""    prior,=[q for q in z['qualification']if int(q['turn'])==turn-15]
    assert prior['reverse_count']=='1'and prior['request_support']=='0'
    old=table(f/'trajectory.csv.policy')
    negative=[x for x in old if x['record']=='turn' and int(x['index'])<turn and float(x['command_deg'])<0.]
    assert len(negative)==1""")
    assert code.count('library(m,folder,[first],False,False)')==1
    code=code.replace('library(m,folder,[first],False,False)','restore_history(m,folder,[first],len(negative))')
    code=code.replace('plan=dict(software=','plan=dict(base=base_code,addon=adapter,previous_reverse=int(negative[0]["index"]),software=')
    env=dict(vars(original),__file__=__file__,restore_history=restore_history,base_code=sha(Path(original.__file__)),
             adapter=sha(Path(__file__).with_name('脱卡步长.py')))
    exec(compile(code,'<direction-restored-peak>','exec'),env)
    env['audit'](U,v,t)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
