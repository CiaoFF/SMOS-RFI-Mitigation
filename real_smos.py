"""Process the two HVV observations and their full-field hexagonal masks."""
import argparse
import json
from pathlib import Path
import re
import sys

from study import OUT, SEED, Clean, Sampler, estimate, load_geometry, np, torch, write
from smos_pipeline import visibility_to_bt
from mitigation import tre_terms
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.spatial import cKDTree

LABELS = {'Input':'Observed', 'CLEAN':'Improved CLEAN', 'RPCA-L':'RPCA-L',
          'RPCA-S':'RPCA-S', 'RNN-DFT':'RNN-DFT', 'VFDM':'VFDM (local)',
          'Guided':'Guided CLEAN', 'Supplied':'Supplied output'}


def mask_indices(geom):
    """Map full hexagon samples to the course crop with xi outermost, eta innermost."""
    i, j = np.mgrid[-125:126, -188:189]
    inside = (3*abs(i)+abs(j) <= 376) & ((i-j) % 2 == 0)
    coords = np.column_stack([i[inside]*np.sqrt(3)*0.0035, j[inside]*0.0035])
    targets = np.column_stack([geom['xi'],geom['eta']])
    error, index = cKDTree(coords).query(targets)
    if len(coords) != 35533 or error.max() > 1e-6 or len(np.unique(index)) != len(targets):
        raise ValueError('Incompatible SMOS imaging coordinates')
    print('grid:',len(coords),len(index),'maximum coordinate error:',error.max())
    return index


def read_observation(path, scene, index, valid):
    sys.modules.setdefault('numpy._core.multiarray',np.core.multiarray)
    raw = torch.load(path, map_location='cpu', weights_only=False)
    mask = np.load(path.with_name('RFI_Mask'+scene+'.npy'))
    if mask.shape != (35533,) or not np.isin(mask,[0,1]).all():
        raise ValueError('Expected 35533 binary mask entries for '+scene)
    aligned = mask[index].astype(bool)
    if (~aligned[valid]).sum() != (mask==0).sum():
        raise ValueError('Annotated pixels fall outside the evaluation field for '+scene)
    for field in ('condition_complex','generated_complex'):
        array = raw[field]
        if array.shape != (69,69) or not np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError('Invalid '+field)
    return raw['condition_complex'].astype(complex),float(raw['NIR']),aligned,raw['generated_complex']


def plot(scene, maps, mask, geom, scores):
    valid = geom['affov_mask']
    x, y = geom['xi'][valid],geom['eta'][valid]
    fig, axes = plt.subplots(3,3,figsize=(8.8,8.1))
    fig.subplots_adjust(left=.045,right=.97,top=.94,bottom=.095,hspace=.37,wspace=.12)
    # A common display range for the two scenes. Metrics use unclipped data.
    order = ['Input','Mask','Supplied','CLEAN','RPCA-L','RPCA-S','RNN-DFT','VFDM','Guided']
    for ax,key in zip(axes.flat,order):
        if key=='Mask':
            colors = ListedColormap(['#bc4619','#d9e6ed'])
            ax.scatter(x,y,c=mask[valid],s=7,lw=0,marker='h',cmap=colors)
            title = 'RFI mask (orange)'
        else:
            pc = ax.scatter(x,y,c=maps[key][valid],s=7,lw=0,marker='h',cmap='turbo',
                            vmin=220,vmax=360)
            title = LABELS[key]+'  |  %.2f K'%scores[key]
        ax.set_title(title,fontsize=10.5,pad=4)
        ax.set_aspect('equal')
        ax.axis('off')
    color = fig.add_axes([.23,.055,.54,.017])
    fig.colorbar(pc,cax=color,orientation='horizontal',extend='both',
                 label='Brightness temperature (K)')
    fig.savefig(OUT/('real_'+scene+'.png'),dpi=220,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parents[1]/'实测数据与掩码')
    folder = parser.parse_args().folder
    observations = sorted(folder.glob('*.pt'))
    if not observations:
        raise FileNotFoundError(folder)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Sampler()
    config = json.loads((OUT/'config.json').read_text())
    geom = load_geometry()
    index = mask_indices(geom)
    valid = geom['affov_mask']
    clean = Clean(geom)
    # Exclude first-use CUDA initialization from single-scene timing.
    model.predict(torch.zeros(1,2,69,69),config['steps'],config['eta'])
    rows = []
    for file in observations:
        scene = re.search(r'[0-9]{9}[HV]{3}',file.name).group()
        dirty,nir,mask,supplied = read_observation(file,scene,index,valid)
        torch.manual_seed(SEED+1)
        outputs, times = estimate(dirty[None],clean,model,config)
        # Follow the template upper-triangle convention for all matrices.
        outputs['Supplied'] = [supplied]
        maps = {key:visibility_to_bt(batch[0],geom)+nir for key,batch in outputs.items()}
        bad = ~mask & valid
        good = mask & valid
        direct = maps['Input']
        print(scene,nir,good.sum(),bad.sum(),'peak:',direct[valid].max(),
              'highest 20 in mask:',bad[np.argsort(np.where(valid,direct,-np.inf))[-20:]].sum())
        scores = {}
        for key,bt in maps.items():
            rmse, penalty = tre_terms(direct,bt,mask,geom)
            scores[key] = rmse+penalty
            rows.append(dict(ID=scene,method=key,NIR_K=nir,natural=int(good.sum()),rfi=int(bad.sum()),
                             preservation_K=rmse,half_gradient_K=penalty,TRE_K=scores[key],
                             TRE_sum_K=rmse+penalty*bad.sum(),
                             peak_K=bt[valid].max(),elapsed_ms=times.get(key,'')))
            print(key,round(rmse,4),round(penalty,4),round(scores[key],4),round(bt[valid].max(),2))
        np.savez_compressed(OUT/('real_'+scene+'.npz'),M=mask,NIR=nir,xi=geom['xi'],eta=geom['eta'],
                            valid=valid,source_index=index,V=dirty,**maps)
        plot(scene,maps,mask,geom,scores)
    write('real_metrics.csv',rows)


if __name__ == '__main__':
    main()
