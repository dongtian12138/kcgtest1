"""Change only the existing wrist residual phase. Re-use the pilot
runner and input registration; select the correct torque reader."""
from 支点 import *
from 动窗实测 import reader
from 同参核查 import procedure
from 配置核对 import model_rules
from 残差换相 import prepare,run_one,read_one

def main(u,v,op,*args):
    s=read(BASE.parent/v/'统一登记.json')
    assert model_rules(s)
    if op=='plan':prepare(u,v)
    elif op=='run':run_one(u,v,*args)
    elif op=='read':procedure(read_one,observe=reader(v))(u,v,*args)
    else:raise ValueError(op)
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),*sys.argv[2:])
