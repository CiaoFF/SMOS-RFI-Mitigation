"""Conditional diffusion on the real and imaginary channels of SMOS visibilities."""
import argparse
import csv
from pathlib import Path
import sys
import time

from smos_pipeline import load_dataset, np, torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent / 'outputs' / 'study'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 20261215


def data():
    # NumPy 2 stores arrays as numpy._core.multiarray in the supplied pickle.
    sys.modules.setdefault('numpy._core.multiarray', np.core.multiarray)
    return load_dataset()


def partition(dataset):
    ids = np.array([s['ID'][:-3] for s in dataset])
    scenes = np.unique(ids)
    pinned = ['691841314', '691834271']
    pool = np.random.default_rng(SEED).permutation(np.setdiff1d(scenes, pinned))
    test = np.isin(ids, pinned + list(pool[:648]))
    val = np.isin(ids, pool[648:973])
    return [np.flatnonzero(m) for m in (~(test | val), val, test)]


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.SiLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = block(6, 24)
        self.low = block(24, 48)
        self.middle = block(48, 64)
        self.up1 = block(112, 48)
        self.up2 = block(72, 24)
        self.out = nn.Conv2d(24, 2, 1)

    def forward(self, x, condition, a, b):
        # Explicit skip predicts epsilon = b*x_t + a*v_theta, with a²+b²=1.
        level = torch.cat([a, b], 1).expand(-1, -1, 69, 69)
        features = torch.cat([x, condition, level], 1)
        high = self.high(F.pad(features, (1, 2, 1, 2)))
        low = self.low(F.avg_pool2d(high, 2))
        mid = self.middle(F.avg_pool2d(low, 2))
        up = self.up1(torch.cat([low, F.interpolate(mid, scale_factor=2)], 1))
        out = self.up2(torch.cat([high, F.interpolate(up, scale_factor=2)], 1))
        return self.out(out)[:, :, 1:70, 1:70]


def schedule(device):
    angle = torch.linspace(0, 1.565, 101, device=device).view(-1, 1, 1, 1)
    return angle.cos(), angle.sin()


def channels(samples, key):
    return torch.stack([s[key] for s in samples]).float()


def train(steps, batch):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    dataset = data()
    tr, val, test = partition(dataset)
    print('split:', len(tr), len(val), len(test), DEVICE)
    samples = [dataset[i] for i in tr]
    clean = channels(samples, 'D_original_tensor')
    mean = clean.mean(0)
    scale = clean.std(0).clamp_min(0.15)
    clean.sub_(mean).div_(scale)
    dirty = channels(samples, 'D_tensor').sub_(mean).div_(scale).clamp_(-8, 8)
    model = UNet().to(DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=6e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=3e-4)
    amp = DEVICE == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    alpha, sigma = schedule(DEVICE)
    start = time.perf_counter()
    losses = []
    with (OUT / 'training.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step','epsilon_mse','lr','elapsed_s'])
        for step in range(1, steps+1):
            ids = torch.randint(len(tr), (batch,))
            target, cond = clean[ids].to(DEVICE), dirty[ids].to(DEVICE)
            t = torch.randint(1, 101, (batch,), device=DEVICE)
            a, b = alpha[t], sigma[t]
            noise = torch.randn_like(target)
            x = a * target + b * noise
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                eps = b * x + a * model(x, cond, a, b)
                loss = F.mse_loss(eps, noise)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            decay.step()
            losses.append(loss.detach())
            if step % 50 == 0 or step == steps:
                value = torch.stack(losses).mean().item()
                losses.clear()
                elapsed = time.perf_counter() - start
                writer.writerow([step,value,decay.get_last_lr()[0],elapsed])
                file.flush()
                if step % 500 == 0 or step == steps:
                    print(step,value,elapsed,flush=True)
                    with (OUT / 'vfdm.tmp').open('wb') as stream:
                        torch.save(dict(weights=model.state_dict(),mean=mean,scale=scale,
                                        steps=step,batch=batch), stream)
                    (OUT / 'vfdm.tmp').replace(OUT / 'vfdm.pt')


class Sampler:
    def __init__(self, device=DEVICE):
        self.device = device
        ckpt = torch.load(OUT / 'vfdm.pt', map_location=device, weights_only=True)
        self.net = UNet().to(device).eval()
        self.net.load_state_dict(ckpt['weights'])
        self.mean, self.scale = ckpt['mean'], ckpt['scale']
        self.alpha, self.sigma = schedule(device)

    @torch.no_grad()
    def predict(self, dirty, steps=20, eta=0.0):
        cond = ((dirty.to(self.device) - self.mean) / self.scale).clamp(-8,8)
        x = torch.randn_like(cond)
        grid = np.linspace(100,0,steps+1).round().astype(int)
        for i, j in zip(grid,grid[1:]):
            a = self.alpha[i:i+1].expand(len(x),1,1,1)
            b = self.sigma[i:i+1].expand_as(a)
            v = self.net(x,cond,a,b)
            x0, eps = a*x - b*v, b*x + a*v
            prev, std = self.alpha[j], self.sigma[j]
            stochastic = eta * std / b * (1 - (a/prev)**2).sqrt()
            x = prev*x0 + (std**2-stochastic**2).clamp_min(0).sqrt()*eps
            if eta and j:
                x += stochastic * torch.randn_like(x)
        output = x * self.scale + self.mean
        z = torch.complex(output[:,0],output[:,1])
        z = (z + z.transpose(1,2).conj()) / 2
        z.diagonal(dim1=1,dim2=2).zero_()
        return z.cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=16000)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.steps, args.batch)
