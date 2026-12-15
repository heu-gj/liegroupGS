"""Sequential isolated processes, fixed alternating order, no test evaluation."""
import os,subprocess,sys,json
from .common import OUT,write,sha,config,CODE

def main():
    order=[(6101,'D'),(6101,'control'),(6102,'control'),(6102,'D'),(6103,'D'),(6103,'control')]
    write(OUT/'formal_order.json',dict(order=order,reason='Fixed alternating order; one CPU worker at a time',planned_total_steps=3600))
    for seed,name in order:
        log=OUT/f'formal_{seed}_{name}_console.log'
        with log.open('x') as f:
            subprocess.run([sys.executable,'-B','-m','ms_se3_deeplie_step1c.train','formal','--model',name,'--seed',str(seed)],stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ.copy())
        print('FORMAL_FINISHED',seed,name,flush=True)
    paths=[OUT/'formal'/f'seed_{s}'/n/'selected.pt' for s,n in order]
    write(OUT/'selection_lock.json',dict(all_training_finished_before_test=True,checkpoints={str(p.relative_to(OUT)):sha(p) for p in paths}))
if __name__=='__main__':main()
