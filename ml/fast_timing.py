"""Interleaved paired latency verification on five validation scenes only."""
import time
import numpy as np
import torch
from train import write_json
from v2_pipeline import ROOT,SceneStore
from fast_inference import OUT,OLD,READ,load_models,fast_probability,postprocess
from inference_search import predict as reference_predict


def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    chosen=READ(OUT/'optimized_configuration.json');baseline=READ(OLD/'selected_model.json')
    assert chosen['policy']['v2_weight']==baseline['v2_weight']
    models=load_models(baseline);names=READ(ROOT/'runs/split.json')['val'][:5];store=SceneStore('train',names)
    def run(kind,image):
        if kind=='reference':return reference_predict(models,image,baseline)
        return postprocess(fast_probability(models,image,chosen['policy'],chosen['engine']),chosen['policy']['threshold'],chosen['postprocess'])
    for kind in ('reference','optimized'):run(kind,store.scenes[names[0]][0])
    samples={'reference':[],'optimized':[]};peaks={'reference':0.,'optimized':0.}
    for repeat in range(2):
        for index,name in enumerate(names):
            order=('reference','optimized') if (repeat+index)%2==0 else ('optimized','reference')
            for kind in order:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                run(kind,store.scenes[name][0]);torch.cuda.synchronize();elapsed=time.perf_counter()-start
                samples[kind].append(elapsed);peaks[kind]=max(peaks[kind],torch.cuda.max_memory_allocated()/2**20)
            print(f'Paired timing repeat {repeat+1}: {name}',flush=True)
    result={'scope':'five identical validation scenes; two repeats; alternating AB/BA order; warm-up excluded; model load/image decoding excluded; CPU postprocessing included',
        'policies':{k:{'seconds':v,'mean_seconds':float(np.mean(v)),'median_seconds':float(np.median(v)),
            'min_seconds':min(v),'max_seconds':max(v),'peak_allocated_mib':peaks[k]} for k,v in samples.items()},
        'mean_speedup':float(np.mean(samples['reference'])/np.mean(samples['optimized'])),
        'median_speedup':float(np.median(samples['reference'])/np.median(samples['optimized'])),
        'test_used':False,'training_steps':0}
    assert result['mean_speedup']>=1.10 and result['median_speedup']>=1.10
    write_json(OUT/'paired_runtime.json',result);print('Interleaved runtime comparison passed.')


if __name__=='__main__':main()
