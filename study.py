"""Evaluate fixed snapshot splits. Run vfdm.py first, then this script."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'

from collections import Counter
import csv
import json
import time
import argparse
from vfdm import OUT, Sampler, SEED, DEVICE, data, channels, partition, torch, np
from smos_pipeline import load_geometry, rmse_affov, ssim_affov
from mitigation import UPPER, Clean, separate, tre

MODES = ['weak','medium','strong','very strong','hybrid']
EXAMPLES = ['691841314VHV','691834271VVH']
METHODS = ['Input','CLEAN','RPCA-L','RPCA-S','RNN-DFT','VFDM','Guided']


def write(name, rows):
    with (OUT/name).open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Imaging:
    def __init__(self, geom):
        self.geom = geom
        self.mask = geom['affov_mask']
        self.f = torch.tensor(geom['F'],device=DEVICE)

    def __call__(self, matrices):
        # Exact same baseline order and multiplicities as visibility_to_bt.
        inv = self.geom['uv_inverse_index']
        vectors = []
        for matrix in matrices:
            v = matrix[UPPER]
            raw = np.concatenate([v.conj(),v])
            value = np.bincount(inv,raw.real) + 1j*np.bincount(inv,raw.imag)
            vectors.append(value / self.geom['uv_counts'])
        batch = torch.tensor(np.array(vectors),device=DEVICE,dtype=torch.complex64)
        return (batch @ self.f.T).real.cpu().numpy().astype(float)

    def metrics(self, ref, test):
        return rmse_affov(ref,test,self.mask), ssim_affov(ref,test,self.mask)


def complex_batch(samples, key):
    t = channels(samples,key).numpy().astype(float)
    return t[:,0]+1j*t[:,1]


def validate(samples, model, imaging):
    ref = imaging(complex_batch(samples,'D_original_tensor'))
    rows = []
    for steps, eta in [(5,0),(20,0),(50,0),(20,0.5),(20,1)]:
        torch.manual_seed(SEED)
        predictions = []
        for start in range(0,len(samples),32):
            batch = samples[start:start+32]
            predictions.extend(model.predict(channels(batch,'D_tensor'),steps,eta))
        metrics = [imaging.metrics(x,y) for x,y in zip(ref,imaging(predictions))]
        rmse, ssim = np.mean(metrics,axis=0)
        rows.append(dict(steps=steps,eta=eta,rmse=rmse,ssim=ssim,n=len(samples)))
    write('validation.csv',rows)
    print(rows)
    return min(rows,key=lambda row:row['rmse'])


def estimate(dirty, clean, model, config):
    timings = {'Input':0}
    outputs = {'Input':dirty}
    def record(method, function):
        start = time.perf_counter()
        outputs[method] = function()
        timings[method] = 1000*(time.perf_counter()-start)/len(dirty)

    record('CLEAN', lambda:[clean(x) for x in dirty])
    record('RPCA-L',lambda:[separate(x) for x in dirty])
    outputs['RPCA-S'] = dirty - outputs['RPCA-L']
    timings['RPCA-S'] = timings['RPCA-L']
    record('RNN-DFT',lambda:[separate(x,True) for x in dirty])
    tensor = torch.tensor(np.stack([dirty.real,dirty.imag],1),dtype=torch.float32)
    record('VFDM',lambda:model.predict(tensor,config['steps'],config['eta']))
    record('Guided',lambda:[clean(x,prior) for x,prior in zip(dirty,outputs['VFDM'])])
    timings['Guided'] += timings['VFDM']
    return outputs,timings


def evaluate(dataset, test, model, imaging, config):
    clean = Clean(imaging.geom)
    torch.manual_seed(SEED+1)
    rows, checks = [], []
    for start in range(0,len(test),32):
        ids = test[start:start+32]
        samples = [dataset[i] for i in ids]
        dirty = complex_batch(samples,'D_tensor')
        outputs, times = estimate(dirty,clean,model,config)
        reference = complex_batch(samples,'D_original_tensor')
        ref = imaging(reference)
        images = {k:imaging(v) for k,v in outputs.items()}
        for j,s in enumerate(samples):
            values = {k:v[j] for k,v in images.items()}
            example = s['ID'] in EXAMPLES
            if example:
                delta = abs(values['Input']-ref[j])
                mask = delta <= np.percentile(delta[imaging.mask],95)
                np.savez(OUT/(s['ID']+'.npz'),reference=ref[j],M=mask,dirty=dirty[j],
                         original=reference[j],nir=float(s['NIR']),**values)
            for k,img in values.items():
                rmse,ssim = imaging.metrics(ref[j],img)
                rows.append(dict(index=ids[j],ID=s['ID'],mode=s['RFI_Mode'],sources=s['RFI_Num'],
                                 method=k,rmse=rmse,ssim=ssim,ms_per_sample=times[k]))
                if example:
                    checks.append(dict(ID=s['ID'],method=k,rmse=rmse,ssim=ssim,
                                       proxy_tre=tre(values['Input'],img,mask,imaging.geom)))
        if start%160 == 0:
            print('test',start+len(samples),flush=True)
    write('metrics.csv',rows)
    write('examples.csv',checks)
    summary = []
    for mode in MODES+['ALL']:
        for k in METHODS:
            subset = [r for r in rows if (mode=='ALL' or r['mode']==mode) and r['method']==k]
            stats = {key:np.mean([r[key] for r in subset]) for key in ['rmse','ssim','ms_per_sample']}
            summary.append(dict(mode=mode,method=k,n=len(subset),**stats))
    write('summary.csv',summary)
    print(summary[-len(METHODS):])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real',help='NPZ with V (69x69 complex), NIR and M (12129 binary pixels)')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Sampler()
    imaging = Imaging(load_geometry())
    if args.real:
        with np.load(args.real) as obs:
            torch.manual_seed(SEED+1)
            config = json.loads((OUT/'config.json').read_text())
            outputs,_ = estimate(obs['V'][None],Clean(imaging.geom),model,config)
            maps = {k:imaging(v)[0] + float(obs['NIR']) for k,v in outputs.items()}
            scores = [dict(method=k,tre=tre(maps['Input'],v,obs['M'],imaging.geom)) for k,v in maps.items()]
            stem = 'real_'+os.path.splitext(os.path.basename(args.real))[0]
            write(stem+'.csv',scores)
            np.savez(OUT/(stem+'.npz'),**maps)
        return
    dataset = data()
    splits = partition(dataset)
    write('split.csv',[dict(index=i,ID=dataset[i]['ID'],mode=dataset[i]['RFI_Mode'],split=name)
         for ids,name in zip(splits,['train','validation','test']) for i in ids])
    for ids in splits:
        print(Counter(dataset[i]['RFI_Mode'] for i in ids))
    config = validate([dataset[i] for i in splits[1]],model,imaging)
    (OUT/'config.json').write_text(json.dumps(config))
    evaluate(dataset,splits[2],model,imaging,config)


if __name__ == '__main__':
    main()
