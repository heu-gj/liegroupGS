"""Sequential independent CUDA1 workers, exact preregistered order."""
import subprocess,sys,time
from .common import *
def main():
    assert read(OUT/'smoke_test_report.json')['passed']
    order=[(6101,'A'),(6101,'B'),(6101,'C'),(6102,'B'),(6102,'C'),(6102,'A'),(6103,'C'),(6103,'A'),(6103,'B')]
    write('formal_execution_order.json',dict(order=order,steps_per_run=600,total_formal_steps=5400,only_physical_GPU=1))
    for seed,group in order:
        with (OUT/f'formal_{seed}_{group}_console.log').open('x') as f:
            subprocess.run([sys.executable,'-B','-m','ms_se3_deeplie_step1c2.train','--seed',str(seed),'--group',group],stdout=f,stderr=subprocess.STDOUT,env=os.environ.copy(),check=True)
        print('FINISHED',seed,group,flush=True)
    selected={str(p.relative_to(OUT)):sha(p) for p in (OUT/'formal').glob('seed_*/*/selected.pt')};assert len(selected)==9
    write('selection_lock.json',dict(checkpoints=selected,natural_unweighted_validation_only=True,all9_completed_before_current_test_evaluation=True))
if __name__=='__main__':main()
