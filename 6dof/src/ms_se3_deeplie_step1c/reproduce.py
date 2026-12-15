"""Explicit opt-in repeat of the fixed protocol into a fresh nested output folder.

Not invoked during the original experiment. No hyperparameter changes accepted.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
from . import common
from .common import CODE,OUT,ROOT,write,sha

BOOTSTRAP="""import runpy,sys
from pathlib import Path
import ms_se3_deeplie_step1c.common as common
common.OUT=Path(sys.argv.pop(1))
module=sys.argv.pop(1)
sys.argv=[module]+sys.argv[1:]
runpy.run_module(module,run_name='__main__')
"""

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',required=True);args=parser.parse_args()
    if not args.run_name.replace('-','').replace('_','').isalnum():raise ValueError('Simple run name required')
    dest=OUT/'reproductions'/args.run_name;dest.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONPATH=str(ROOT/'6dof/src'))
    from .protection import inventory
    before=inventory();write(dest/'protected_before.json',before)
    for name in ['protocol_lock.json','step1C_protocol.md','pretraining_source_lock.json']:
        with (dest/name).open('xb') as f:f.write((OUT/name).read_bytes())
    def run(mod,*argv,label=None):
        key=label or mod
        with (dest/(key+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-B','-c',BOOTSTRAP,str(dest),'ms_se3_deeplie_step1c.'+mod,*argv],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('REPRODUCE',key,flush=True)
    run('tests');run('train','tiny',label='learnability')
    order=[(6101,'D'),(6101,'control'),(6102,'control'),(6102,'D'),(6103,'D'),(6103,'control')]
    write(dest/'formal_order.json',dict(order=order))
    for seed,name in order:run('train','formal','--model',name,'--seed',str(seed),label=f'formal_{seed}_{name}')
    write(dest/'selection_lock.json',dict(all_training_finished_before_test=True,checkpoints={str(p.relative_to(dest)):sha(p) for p in (dest/'formal').glob('seed_*/*/selected.pt')}))
    for mod in ['evaluate','diagnostics','review','plots','supplement']:run(mod)
    now=inventory();changed=[p for p,v in before['files'].items() if now['files'].get(p)!=v]
    added=sorted(set(now['files'])-set(before['files']));passed=not changed and not added and before['links']==now['links']
    write(dest/'protection_verification.json',dict(passed=passed,protected_file_count=len(before['files']),changed_missing=changed,added=added,symlinks_unchanged=before['links']==now['links']))
    if not passed:raise AssertionError('Historical files changed')
    run('report');write(dest/'reproduction_completed.json',dict(fixed_protocol=True,output=str(dest)))
if __name__=='__main__':main()
