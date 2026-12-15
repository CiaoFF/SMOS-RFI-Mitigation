"""Generate report figures from the study outputs on Windows."""
import csv
import numpy as np
from smos_pipeline import load_geometry, plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch
from vfdm import OUT, data
from study import EXAMPLES, METHODS

plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
blue, teal, orange = '#174769','#007E78','#B94F1D'


def save(fig, name):
    fig.savefig(OUT/(name+'.png'),dpi=225,bbox_inches='tight',pad_inches=0.05)
    plt.close(fig)


def overview():
    ds = data()
    intensity = np.concatenate([x['RFI_Intensity'] for x in ds])
    sources = np.array([x['RFI_Num'] for x in ds])
    print('sources',len(intensity),np.bincount(sources),np.percentile(intensity,[0,25,50,75,100]))
    fig,axes = plt.subplots(1,2,figsize=(8.6,2.7),constrained_layout=True)
    axes[0].bar(np.arange(1,sources.max()+1),np.bincount(sources)[1:],color=blue)
    axes[0].set(xlabel='每个样本的干扰源数',ylabel='样本对数')
    axes[1].hist(intensity,bins=np.geomspace(intensity.min(),intensity.max(),40),color=teal)
    axes[1].set(xscale='log',xlabel='单源强度（数据集原值，对数轴）',ylabel='干扰源数')
    save(fig,'statistics')
    with (OUT/'training.csv').open() as f:
        steps,loss,lr,elapsed = np.array([list(map(float,row.values())) for row in csv.DictReader(f)]).T
    fig,axs = plt.subplots(1,2,figsize=(8.6,2.75),constrained_layout=True)
    axs[0].plot(steps,loss,color='#9BBFCB',lw=1,label='50 步平均')
    axs[0].plot(steps[9:],np.convolve(loss,np.ones(10)/10,'valid'),color=blue,label='500 步移动平均')
    axs[0].set(xlabel='训练步数',ylabel='噪声预测 MSE')
    axs[0].legend(frameon=False)
    axs[1].plot(steps,lr*1e4,color=teal)
    axs[1].set(xlabel='训练步数',ylabel=r'学习率（$\times 10^{-4}$）')
    print('loss',loss[:10].mean(),loss[-10:].mean())
    for ax in axs:
        ax.grid(axis='y',alpha=.2)
    save(fig,'training')


def maps():
    geom = load_geometry()
    mask = geom['affov_mask']
    x,y = geom['xi'][mask],geom['eta'][mask]
    samples = [np.load(OUT/(key+'.npz')) for key in EXAMPLES]
    fig,axes = plt.subplots(2,3,figsize=(9,5.4),constrained_layout=True)
    for row,(case,label) in enumerate(zip(samples,['弱干扰','混合干扰'])):
        for col,(title,key) in enumerate(zip(['参考幅值','污染幅值','干扰幅值'],['original','dirty',None])):
            ax = axes[row,col]
            v = case[key] if key else case['dirty']-case['original']
            im = ax.imshow(abs(v),norm=LogNorm(.01,50),cmap='viridis',interpolation='nearest')
            ax.set(title=title if row==0 else '',xticks=[0,34,68],yticks=[0,34,68])
            if col==0:
                ax.set_ylabel(label+' · 天线行号')
            if row:
                ax.set_xlabel('天线列号')
    fig.colorbar(im,ax=axes,label='可见度幅值')
    save(fig,'visibility')
    for case,key in zip(samples,EXAMPLES):
        fig,axes = plt.subplots(4,4,figsize=(9.2,8.65),constrained_layout=True)
        lo,hi = np.percentile(case['reference'][mask]+case['nir'],[0,100])
        for i,method in enumerate(['reference']+METHODS):
            for residual in (0,1):
                ax = axes[2*(i//4)+residual,i%4]
                if residual:
                    val = case[method]-case['reference']
                    color,limits = 'RdBu_r',(-25,25)
                else:
                    val = case[method]+case['nir']
                    color,limits = 'turbo',(lo,hi)
                if method=='reference' and residual:
                    ax.scatter(x,y,c=case['M'][mask],s=5,cmap='Greys_r',vmin=-.4,vmax=1.3,lw=0,marker='h')
                    ax.set_title('深色为模拟异常区',fontsize=9)
                else:
                    pc = ax.scatter(x,y,c=val[mask],s=5,lw=0,cmap=color,vmin=limits[0],vmax=limits[1],marker='h')
                    if residual:
                        diff = pc
                    else:
                        bt = pc
                        ax.set_title({'reference':'参考','Input':'污染','Guided':'引导 CLEAN'}.get(method,method),fontsize=11)
                ax.set_aspect('equal')
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i%4==0:
                    ax.set_ylabel('残差' if residual else '亮温')
        fig.colorbar(bt,ax=axes[:2],label='亮温 / K',shrink=.8)
        fig.colorbar(diff,ax=axes[2:],label='残差 / K',shrink=.8,extend='both')
        save(fig,key)


def flow():
    fig,ax = plt.subplots(figsize=(9.2,2.65))
    ax.set(xlim=(0,10),ylim=(0,3))
    ax.axis('off')
    def box(x,y,w,label,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.78,boxstyle='round,pad=0.04',ec=color,fc='#F4F8FB'))
        ax.text(x+w/2,y+.39,label,ha='center',va='center',color=color,fontsize=10)
    def arrow(x,y,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=blue,lw=1.4))
    box(.1,1.95,2,'干净可见度 + 噪声\n随机时刻 t',blue)
    box(.1,.33,2,'污染矩阵 R\n实部与虚部',teal)
    box(2.9,1.13,1.7,'拼接 6 通道\n补至 72 × 72',blue)
    box(5.25,1.13,2.0,'U-Net + 跳接\n24 → 48 → 64',blue)
    box(7.95,1.95,1.95,'训练\n噪声预测误差',orange)
    box(7.95,.33,1.95,'采样\n反向更新与投影',teal)
    arrow(2.13,2.34,2.86,1.71)
    arrow(2.13,.72,2.86,1.33)
    arrow(4.65,1.52,5.21,1.52)
    arrow(7.3,1.71,7.9,2.34)
    arrow(7.3,1.33,7.9,.72)
    save(fig,'network')


if __name__ == '__main__':
    overview()
    flow()
    maps()
