"""Export completed peptide reports without copying generated sequence banks."""
from pathlib import Path
import argparse
import json
import shutil


def export(run,out):
    status=json.loads((run/'progress.json').read_text())
    if status['status']!='complete':raise RuntimeError('Run is not complete')
    out.mkdir(parents=True,exist_ok=True)
    for p in run.iterdir():
        if p.is_file() and p.suffix in ('.json','.md','.log'):
            shutil.copy2(p,out/p.name)
    if (run/'test_canonical_K16.json').exists():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        values=['independent','joint','common']
        fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
        for ax,k in zip(axes,[16,32,100]):
            data=json.loads((run/f'test_canonical_K{k}.json').read_text())['results']
            for shift,timing,color in [(0,'independent','#3b7394'),(.35,'shared','#c77a35')]:
                ax.bar([i+shift for i in range(3)],[100*data[f'{timing}_{v}']['summary']['hit_rate']['mean'] for v in values],width=.35,label=timing,color=color)
            ax.set_xticks([i+.175 for i in range(3)],['Independent\nvalues','Joint\nvalues','Common\ncoupling'])
            ax.set_title(f'K={k}');ax.set_ylabel('Exact motif completion (%)');ax.legend(fontsize=8)
        fig.suptitle('Frozen PepDFM: held-out residue/motif completion')
        fig.savefig(out/'native_comparison.png',dpi=180);fig.savefig(out/'native_comparison.pdf');plt.close(fig)
    print('Exported',run,'to',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.run,a.out)
