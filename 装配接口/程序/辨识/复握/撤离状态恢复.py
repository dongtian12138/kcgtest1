"""Recover the shoulder registration only at a real turn checkpoint.
A release checkpoint id can equal a future shoulder index arithmetically,
but its on-disk registration belongs to a completed, earlier grasp.
This change is confined to the independent continuation library."""
import inspect,sys,json,hashlib
from pathlib import Path
import 离手保持 as hold
def run(e,tag,o):
    fire=e/'整程'/tag/'finish';a=max(int(q.name.split('_')[-1])for q in fire.glob('trajectory.csv.at_*'))
    turns=hold.table(fire/'trajectory.csv.shoulder')
    last=int(turns[-1]['measure'])+3
    assert a>last+5 and last==int(hold.table(fire/'trajectory.csv.qualification')[-1]['turn'])
    pattern='    changed=once(s,key,key+\'\\n\'+extra)'
    start='if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;'
    restore='if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder='+str(last)+';'
    transform=hold.once(inspect.getsource(hold.library),pattern,pattern+'\n    changed=once(changed,'+repr(start)+','+repr(restore)+')')
    scope=dict(vars(hold),__file__=str(Path(__file__).resolve()))
    exec(compile(transform+'\n'+inspect.getsource(hold.evaluate),'<hold-release>','exec'),scope)
    print('restore',a,'last actual shoulder',last,flush=True)
    scope['evaluate'](e,tag,o)
    result=o/(tag+'.json');record=hold.read(result)
    record['restoration']=dict(station=a,shoulder=last,source=hold.sha(fire/'trajectory.csv.shoulder'),engine=hold.sha(Path(hold.__file__)))
    result.write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
