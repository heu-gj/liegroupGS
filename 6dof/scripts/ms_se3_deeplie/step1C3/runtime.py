"""CPU warmed repeated diagnostics, no training and no new model selection."""
from common import *
import tracemalloc,statistics,gc

def main():
    setup();X,_=fixed();poses=se3_exp(X);agg=Aggregation('D',CFG);control=Aggregation('control',CFG);rows=[];profiles=[]
    for seed,offset in zip(SEEDS,[0,128,256]):
        ix=torch.arange(offset,offset+128)%len(poses);T=poses[ix];I=torch.eye(4).expand(len(ix),4,4)
        def common_terms():return agg.terms(residual(I,T))
        def closed():
            u=residual(I,T)/D;out=0.
            for z,(a,b) in [(u[:,:3],CFG['D']['rotation_ab']),(u[:,3:],CFG['D']['translation_ab'])]:
                q=z.square().sum(-1);out=out+.25*q+.5*a*torch.log1p(q/a)+.25*b*torch.log1p(q/b)
            return out
        funcs={name:(lambda ks=ks:common_terms()[:,list(ks)].sum(-1)) for name,ks in SUBSETS.items()}
        funcs['single_control']=lambda:control(residual(I,T));funcs['same_D_closed_form_identity']=closed
        cp=load(C2/f'formal/seed_{seed}/A/selected.pt');m=Predictor(CFG,seed);m.load_state_dict(cp['model']);signature=m.signature()
        d=load(C/'datasets/val.pt');xx=d['features'][:128];anchor=d['observations'][:128,0]
        funcs['shared_predictor_A']=lambda:m(xx,anchor)
        with torch.no_grad():
            assert torch.allclose(funcs['S+M+L'](),closed(),atol=1e-10,rtol=1e-12)
            for name,fn in funcs.items():
                for _ in range(20):fn()
                times=[]
                for _ in range(100):
                    st=time.perf_counter_ns();result=fn();times.append((time.perf_counter_ns()-st)/1e9)
                gc.collect();tracemalloc.start();result=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
                rows.append(dict(seed=seed,interface=name,batch_size=128,warmup=20,repetitions=100,mean_seconds=statistics.mean(times),std_seconds=statistics.stdev(times),
                    mean_us_per_pose=statistics.mean(times)/128*1e6,process_peak_RSS_MiB=rss,Python_tracemalloc_peak_bytes=peak,
                    output_bytes=result.numel()*result.element_size(),CPU_native_tensor_peak='unavailable: Python allocator excludes native torch tensors',
                    predictor_parameters=2054 if name=='shared_predictor_A' else 0,trainable_loss_parameters=0,
                    implementation='all three existing terms computed then diagnostic subset mask' if name in SUBSETS else ('same exact D scalar written as algebraic identity, not retrained new architecture' if name=='same_D_closed_form_identity' else 'unaltered historic implementation'),
                    shared_group_math_included=name!='shared_predictor_A',device='CPU',dtype='float64',threads=2))
                if seed==SEEDS[0]:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True,with_flops=True) as prof:fn()
                    events=[dict(operator=e.key,count=e.count,supported_flops=e.flops,self_cpu_memory_bytes=e.self_cpu_memory_usage) for e in prof.key_averages()]
                    profiles.append(dict(interface=name,events=events,total_supported_flops=sum(e['supported_flops'] for e in events),operator_calls=sum(e['count'] for e in events),
                       caveat='Supported FLOPs are not the complete SE3/nonlinear FLOP count; memory events are allocations/deallocations not a reconstructed native tensor peak.'))
        assert signature==m.signature()
    csvwrite('runtime_comparison.csv',rows);write('runtime_operator_profiles.json',dict(rows=profiles))
    write('runtime_protocol.json',dict(threads=2,device='CPU only',dtype='float64',warmup=20,repetitions=100,batch=128,all_raw_repetitions_mean_std_reported=True,
        single_double_triple_warning='Diagnostic loss deletion still executes all base terms. Its timing cannot estimate an independently implemented/trained single-scale model cost. Shared predictor and same-D closed identity separately measured.',
        peak_memory_definition='Process ru_maxrss high water includes imported torch/checkpoints; Python tracemalloc excludes tensor storage. No claim of isolated native CPU tensor peak.',
        no_new_training=True))
    print('RUNTIME_PASS',len(rows),flush=True)
if __name__=='__main__':main()
