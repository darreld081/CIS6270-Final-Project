"""Export complete suite results, seed-level CSV, and standalone comparison figures."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    progress = json.loads((args.run_dir / 'progress.json').read_text())
    if progress['status'] != 'complete':
        raise RuntimeError('Suite is incomplete; leave the live partial report in the run directory')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for source in sorted(args.run_dir.glob('*.json')):
        data = json.loads(source.read_text())
        if 'results' in data:
            groups[source.stem] = data
        shutil.copy2(source, args.out_dir / source.name)
    for source in args.run_dir.glob('*.md'):
        shutil.copy2(source, args.out_dir / source.name)
    if (args.run_dir / 'run.log').exists():
        shutil.copy2(args.run_dir / 'run.log', args.out_dir / 'run.log')
    rows = []
    for name, data in groups.items():
        # Combined groups repeat raw observations; CSV retains original groups only.
        if 'groups' in data:
            continue
        for method, result in data['results'].items():
            for r in result['per_run']:
                row = dict(group=name, checkpoint=data['slot'], split=data['split'],
                           steps=data['steps'], samples=data['samples'], seed=r['seed'], method=method,
                           hit_rate=r['motif']['hit_rate'], half1_hit_rate=r['motif']['half1_hit_rate'],
                           half2_hit_rate=r['motif']['half2_hit_rate'], fbd=r['fbd'],
                           k562_probability=r['k562_prob_mean'], diversity=r['mean_pairwise_hamming'],
                           unique_fraction=r['unique_fraction'], memorization=r.get('memorization_fraction'),
                           gc=r['gc_generated_mean'], ms_per_seq=r['ms_per_seq'])
                for k in ('3', '4', '6'):
                    row.update({f'{key}_{k}': r[key][k] for key in
                                ('kmer_jsd', 'outside_kmer_jsd', 'spanning_kmer_jsd')})
                rows.append(row)
    with (args.out_dir / 'per_seed_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    cells = [f'{timing}_{value}' for timing in ('independent', 'shared')
             for value in ('independent', 'joint', 'common')]
    labels = ['Independent\nvalues', 'Joint\nvalues', 'Common\ncoupling'] * 2
    colors = ['#4879a5', '#cc7b35', '#378b70'] * 2
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for index, k in enumerate((16, 32)):
        group = groups[f'test_across_checkpoints_K{k}']['results']
        for j, (metric, title, factor) in enumerate([
                ('hit_rate_mean', 'Exact motif hit rate (%)', 100),
                ('fbd_mean', 'FBD (lower is better)', 1),
                ('spanning_kmer_jsd_mean', 'Motif-spanning 4-mer JS', 1)]):
            values = [group[c]['summary'][metric] for c in cells]
            if j == 2:
                values = [v['4'] for v in values]
            ax = axes[index, j]
            bars = ax.bar(np.arange(6), np.array(values)*factor, color=colors)
            for bar in bars[3:]:
                bar.set_hatch('//')
            ax.set_xticks(np.arange(6), labels, fontsize=8)
            ax.set_title(f'K={k}: {title}')
            ax.axhline(values[1]*factor, color='#777777', linestyle=':', linewidth=1)
            ax.grid(axis='y', alpha=.15)
            ax.set_axisbelow(True)
    fig.suptitle('Common coupling at fixed guidance: held-out chr1, three denoisers\n'
                 'Solid: independent timing; hatched: shared timing; dotted: independent-timing joint baseline', fontsize=12)
    fig.savefig(args.out_dir / 'primary_comparison.png', dpi=180)
    fig.savefig(args.out_dir / 'primary_comparison.pdf')
    plt.close(fig)
    lines = ['# Full non-LLM common-coupling results', '',
             'All planned stages completed. Primary held-out results use 1,024 sequences per sampling seed, three seeds, and three independently trained denoisers.', '',
             '| Budget | Value coupling / timing | Hit (%) | Change vs joint (pp) | FBD | Span JS | Out JS | Diversity |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for k in (16, 32):
        results = groups[f'test_across_checkpoints_K{k}']['results']
        for timing in ('independent', 'shared'):
            base = results[f'{timing}_joint']['summary']
            for value in ('joint', 'common'):
                s = results[f'{timing}_{value}']['summary']
                lines.append(f'| {k} | {value} / {timing} | {100*s["hit_rate_mean"]:.2f} | '
                             f'{100*(s["hit_rate_mean"]-base["hit_rate_mean"]):+.2f} | '
                             f'{s["fbd_mean"]:.4f} | {s["spanning_kmer_jsd_mean"]["4"]:.5f} | '
                             f'{s["outside_kmer_jsd_mean"]["4"]:.5f} | {s["diversity_mean"]:.4f} |')
    lines += ['', 'These are observed differences; shared seed labels do not establish paired outcomes. No statistical superiority is claimed.', '',
              'See [the full tables](summary.md), [seed-level metrics](per_seed_metrics.csv), and [the comparison figure](primary_comparison.png).', '',
              'Checkpoint, classifier, source, sample-count and runtime provenance are in [manifest.json](manifest.json). Policy selection was frozen on chr2 before chr1 evaluation; see [the selection](frozen_policy_selection.json) and [holdout lock](holdout_lock.json).', '',
              'The live run directory retains generated sequences and per-task recovery records; these are not duplicated in this report directory.']
    (args.out_dir / 'README.md').write_text('\n'.join(lines) + '\n')
    print(f'Exported {len(groups)} groups, {len(rows)} seed-level records to {args.out_dir}')


if __name__ == '__main__':
    main()
