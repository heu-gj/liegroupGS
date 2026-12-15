"""Each candidate in a fresh CPU subprocess; no learned encoder/predictor is instantiated."""
from candidates import *
import tracemalloc,subprocess

def rss_current():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])*1024

def worker(name):
    setup();x,_,_=fixture();rows=[];samples=[]
    with torch.no_grad():
        for window,start in enumerate([0,128,256]):
            t=se3_exp(x[start:start+128])
            for mode in ['feature_from_T','score_from_T']:
                fn=(lambda:feature(name,t)) if mode=='feature_from_T' else (lambda:loss(name,t))
                for _ in range(20):fn()
                times=[];before=rss_current()
                for _ in range(100):
                    begin=time.perf_counter_ns();out=fn();times.append((time.perf_counter_ns()-begin)/1e6)
                tracemalloc.start();memory_out=fn();_,python_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                rows.append(dict(candidate=name,mode=mode,window=window,batch=len(t),warmup=20,repeats=100,mean_batch_ms=sum(times)/len(times),std_batch_ms=float(torch.tensor(times).std(unbiased=False)),
                   median_batch_ms=float(torch.tensor(times).median()),mean_us_per_pose=sum(times)/len(times)*1000/len(t),output_tensor_bytes=out.numel()*out.element_size(),
                   process_RSS_before_bytes=before,process_RSS_after_bytes=rss_current(),process_RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,python_tracemalloc_peak_bytes=python_peak,
                   native_tensor_isolated_peak='not_available',trainable_parameters=0))
                samples.append(dict(candidate=name,mode=mode,window=window,batch_ms=times))
    write(f'runtime/{name}.json',dict(rows=rows,samples=samples,torch_version=torch.__version__,cpu_threads=torch.get_num_threads(),cuda_initialized=torch.cuda.is_initialized(),fresh_candidate_subprocess=True))

def main():
    for name in NAMES:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'worker',name],check=True,env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
        print('Runtime completed',name,flush=True)
    rows=[]
    dims=dict(baseline=6,A=9,B=6,C=30,D=12)
    theory=dict(baseline='SO3 principal Log + V inverse; O(3^3) fixed',A='K=3 point actions: O(K*3^2)',B='principal Log + rank-one SPD square root: O(6) after Log',C='K=3 congruences 4x4: O(K*4^3)',D='R/t extraction, fixed scale: O(12)')
    for name in NAMES:
        dat=read(OUT/f'runtime/{name}.json')
        for mode in ['feature_from_T','score_from_T']:
            rr=[r for r in dat['rows'] if r['mode']==mode]
            rows.append(dict(candidate=name,mode=mode,output_feature_dimension=dims[name],trainable_parameters=0,SPD_dimension=dims[name],theoretical_cost=theory[name],
              mean_batch128_ms=sum(r['mean_batch_ms'] for r in rr)/3,mean_us_per_pose=sum(r['mean_us_per_pose'] for r in rr)/3,
              within_window_std_batch_ms_mean=sum(r['std_batch_ms'] for r in rr)/3,windows=3,repeats_per_window=100,warmup_per_window=20,
              max_process_RSS_high_water_MiB=max(r['process_RSS_high_water_bytes'] for r in rr)/2**20,max_python_peak_bytes=max(r['python_tracemalloc_peak_bytes'] for r in rr),
              output_tensor_bytes=rr[0]['output_tensor_bytes'],native_tensor_isolated_peak='not_available',input_T_batch_bytes=128*16*8,
              assumptions='fixed analytic buffers; identity output SPD; no neural inference or data loading in timed path'))
    csvwrite('complexity_comparison.csv',rows)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[2])
    else:main()
