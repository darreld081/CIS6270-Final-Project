"""Resumable full-scale non-LLM benchmark suite. See docs/common_coupling_suite.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/learned_timing'))

import numpy as np
import torch
from dfm.data import file_sha256
from dfm.experiment import aggregate_run_metrics, format_summary_markdown, load_experiment_assets, run_method_seeds
from dfm.guided_sampler import apply_overwrite
from dfm.motif import default_tal1_motif, evaluate_motif, held_out_motif_specs
from dfm.policies import ExpressionPolicy, constant_candidates, hand_written_candidates, simple_searched_candidates, select_best_policy


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def core():
    cells = [{'name': n, 'method': n} for n in ('unguided', 'overwrite', 'clamp')]
    for timing in ('independent', 'shared'):
        for value in ('independent', 'joint', 'common'):
            cells.append(dict(name=f'{timing}_{value}', method='motif_dfm', timing=timing,
                              value=value, gamma=20000.0,
                              expr='1.0 if (m1 > 0 and m2 > 0) else 0.25' if timing == 'shared' else '0.0'))
    return cells


def supplementary():
    cells = []
    for value in ('joint', 'common'):
        for strength in (1.0, 1.15, 1.4, 2.0):
            cells.append(dict(name=f'{value}_strength_{strength:g}', advanced=True,
                              coupling=int(value == 'common'), strength=strength))
        for name, timing, schedule in [('shared', 1, 1.0), ('stratified', 2, 1.0),
                                       ('earlier', 0, 0.85), ('later', 0, 1.2)]:
            cells.append(dict(name=f'{value}_{name}', advanced=True, coupling=int(value == 'common'),
                              strength=1.0, advanced_timing=timing, schedule=schedule))
    return cells


class Suite:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.ckpts = args.checkpoints
        sources = [Path(__file__), *sorted((ROOT / 'src/dfm').glob('*.py')),
                   ROOT / 'experiments/learned_timing/advanced_kernel.py',
                   ROOT / 'experiments/learned_timing/sampler_experiment.py']
        config = dict(protocol='common_non_llm_v1', checkpoints=[dict(path=str(p), sha256=file_sha256(p)) for p in self.ckpts],
                      classifier_sha256=file_sha256(ROOT / 'checkpoints/fbd_classifier.pt'),
                      source_sha256={str(p.relative_to(ROOT)): file_sha256(p) for p in sources},
                      device=args.device, batch_size=args.batch_size, torch=torch.__version__, numpy=np.__version__,
                      validation_samples=args.val_samples, test_samples=args.test_samples,
                      appendix_test_samples=args.appendix_samples, seeds=[0, 1, 2],
                      test_seeds=[1501, 1502, 1503], appendix_test_seeds=[1401, 1402],
                      stages=args.stages, gamma_values=[0, 10, 50, 200, 1000, 5000, 20000, 50000, 100000, 250000],
                      policy_budget=8, kmer_sizes=[3, 4, 6], hamming_pairs=50000,
                      precision='float32', cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False)
        self.manifest = self.out / 'manifest.json'
        if self.manifest.exists() and json.loads(self.manifest.read_text()) != config:
            raise ValueError('Existing output has a different protocol, code, checkpoint, or runtime; use a new directory')
        save(self.manifest, config)
        self.slot = None
        self.all_groups = {}
        self.completed = 0
        self.started = time.time()

    def load(self, slot):
        if self.slot == slot:
            return
        if self.slot is not None:
            del self.model, self.classifier
            self.advanced = None
            if self.args.device == 'cuda':
                torch.cuda.empty_cache()
        self.model, self.classifier, self.splits, manifest, device = load_experiment_assets(
            self.ckpts[slot], ROOT / 'data/raw', ROOT / 'checkpoints/fbd_classifier.pt', self.args.device)
        if self.classifier is None:
            raise RuntimeError('FBD classifier required')
        save(self.out / 'data_manifest.json', manifest)
        self.slot = slot
        self.advanced = None

    @torch.inference_mode()
    def run(self, slot, split, spec, k, n, seeds, cell):
        self.load(slot)
        records = []
        for seed in seeds:
            task = dict(slot=slot, split=split, spec=asdict(spec), steps=k, samples=n, seed=seed, cell=cell)
            ident = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:24]
            path = self.out / 'tasks' / f'{ident}.json'
            seq_path = self.out / 'sequences' / f'{ident}.npy'
            if path.exists():
                record = json.loads(path.read_text())
                if record['task'] != task:
                    raise ValueError('Cache identity collision')
                records.append(record['metrics'])
                continue
            t0 = time.perf_counter()
            print(f'START slot={slot} {split} {spec.name} K={k} N={n} seed={seed} {cell["name"]}', flush=True)
            if cell.get('advanced'):
                from advanced_kernel import Benchmark, Action, fixed
                if self.advanced is None:
                    self.advanced = Benchmark(self.ckpts[slot], self.args.device, self.args.batch_size)
                action = Action(timing=cell.get('advanced_timing', 0), coupling=cell['coupling'],
                                strength=cell['strength'], schedule=cell.get('schedule', 1.0))
                if k != 16 or spec != default_tal1_motif():
                    raise ValueError('Appendix kernel requires canonical layout and K=16')
                sequences, counts = self.advanced.generate_advanced(seed, n, fixed(action))
                if self.args.device == 'cuda':
                    torch.cuda.synchronize()
                ms = 1000 * (time.perf_counter() - t0) / n
                metrics = evaluate_motif(sequences, self.splits[split], spec, train=self.splits['train'],
                                         fbd_model=self.classifier, device=self.args.device, seed=seed)
                metrics.update(seed=seed, ms_per_seq=ms, action_counts=counts)
            elif cell['method'] == 'overwrite':
                # Reuse precisely the unguided samples, including for transfer layouts.
                base = self.run(slot, split, spec, k, n, [seed], dict(name='unguided', method='unguided'))
                base_task = dict(task, cell=dict(name='unguided', method='unguided'))
                base_id = hashlib.sha256(json.dumps(base_task, sort_keys=True).encode()).hexdigest()[:24]
                t_overwrite = time.perf_counter()
                sequences = apply_overwrite(np.load(self.out / 'sequences' / f'{base_id}.npy'), spec)
                ms = base['per_run'][0]['ms_per_seq'] + 1000 * (time.perf_counter() - t_overwrite) / n
                metrics = evaluate_motif(sequences, self.splits[split], spec, train=self.splits['train'],
                                         fbd_model=self.classifier, device=self.args.device, seed=seed)
                metrics.update(seed=seed, ms_per_seq=ms)
            else:
                kwargs = {key: cell[key] for key in ('gamma', 'timing', 'value') if key in cell}
                if 'expr' in cell:
                    kwargs['policy'] = ExpressionPolicy(cell['expr'], name=cell['name'], family=cell.get('family', 'fixed'))
                result = run_method_seeds(cell['method'], self.model, spec, self.splits[split],
                    train=self.splits['train'], fbd_model=self.classifier, num_samples=n, num_steps=k,
                    batch_size=self.args.batch_size, seeds=[seed], device=self.args.device,
                    return_sequences=True, **kwargs)
                sequences = result['sequences_by_seed'][seed]
                metrics = result['per_run'][0]
            seq_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(seq_path, sequences)
            save(path, dict(task=task, metrics=metrics, elapsed_seconds=time.perf_counter()-t0))
            records.append(metrics)
            self.completed += 1
            save(self.out / 'progress.json', dict(status='running', new_tasks_completed=self.completed,
                 cached_tasks=len(list((self.out / 'tasks').glob('*.json'))), last_task=task,
                 elapsed_seconds=time.time()-self.started))
            print(f'DONE hit={metrics["motif"]["hit_rate"]:.4f} FBD={metrics["fbd"]:.5f} seconds={time.perf_counter()-t0:.1f}', flush=True)
        return dict(cell=cell, summary=aggregate_run_metrics(records), per_run=records)

    def group(self, name, cells, slot=0, split='val', spec=None, k=16, n=None, seeds=None):
        spec = spec or default_tal1_motif()
        n = n or (self.args.val_samples if split == 'val' else self.args.test_samples)
        seeds = seeds or ([0, 1, 2] if split == 'val' else [1501, 1502, 1503])
        results = {}
        for cell in cells:
            results[cell['name']] = self.run(slot, split, spec, k, n, seeds, cell)
            save(self.out / f'{name}.json', dict(slot=slot, split=split, spec=asdict(spec), steps=k, samples=n,
                                               seeds=seeds, results=results))
        self.all_groups[name] = results
        (self.out / f'{name}.md').write_text(format_summary_markdown([(key, r['summary']) for key, r in results.items()]) + '\n')
        self.report()
        return results

    def report(self):
        sections = ['# Non-LLM common-coupling benchmarks', '',
                    'Partial results until progress.json reports complete. See manifest.json for the exact protocol.', '',
                    'Quality deltas compare to independent timing with joint values within each group.',
                    'Positive hit deltas favor the candidate. Quality limits: FBD +0.025, Span JS +0.006, Out JS +0.0003, diversity -0.003.',
                    'Same seed labels across main value modes do not establish paired outcomes; no paired confidence intervals are claimed.', '']
        for name, results in self.all_groups.items():
            sections += [f'## {name}', '', format_summary_markdown([(key, r['summary']) for key, r in results.items()]), '']
            anchor = results.get('independent_joint', results.get('joint_strength_1'))
            if anchor:
                a = anchor['summary']
                sections += ['| Candidate | Hit delta (pp) | FBD delta | Span JS delta | Out JS delta | Diversity delta | Quality limits |',
                             '|---|---:|---:|---:|---:|---:|---|']
                for key, record in results.items():
                    b = record['summary']
                    h = 100*(b['hit_rate_mean']-a['hit_rate_mean'])
                    f = b['fbd_mean']-a['fbd_mean']
                    s = b['spanning_kmer_jsd_mean']['4']-a['spanning_kmer_jsd_mean']['4']
                    o = b['outside_kmer_jsd_mean']['4']-a['outside_kmer_jsd_mean']['4']
                    d = b['diversity_mean']-a['diversity_mean']
                    ok = f <= .025 and s <= .006 and o <= .0003 and d >= -.003
                    sections.append(f'| {key} | {h:+.3f} | {f:+.5f} | {s:+.6f} | {o:+.6f} | {d:+.6f} | {"pass" if ok else "fail"} |')
                sections.append('')
        (self.out / 'summary.md').write_text('\n'.join(sections) + '\n')

    def combine(self, name, groups):
        combined = {}
        for key in self.all_groups[groups[0]]:
            runs = [run for group in groups for run in self.all_groups[group][key]['per_run']]
            combined[key] = dict(summary=aggregate_run_metrics(runs), per_run=runs)
        self.all_groups[name] = combined
        save(self.out / f'{name}.json', dict(groups=groups, results=combined))
        (self.out / f'{name}.md').write_text(format_summary_markdown(
            [(key, row['summary']) for key, row in combined.items()]) + '\n')
        self.report()

    def execute(self):
        winners = []
        stages = self.args.stages
        if 'ablation' in stages:
            for k in (16, 32):
                self.group(f'validation_ablation_K{k}', core(), k=k)
        if 'guidance' in stages:
            gammas = json.loads(self.manifest.read_text())['gamma_values']
            for k in (16, 32, 128):
                cells = [dict(name='unguided', method='unguided')]
                for value in ('independent', 'joint', 'common'):
                    for gamma in gammas:
                        cells.append(dict(name=f'{value}_gamma_{gamma}', method='motif_dfm',
                                          timing='independent', value=value, gamma=gamma, expr='0.0'))
                self.group(f'validation_guidance_K{k}', cells, k=k)
        if 'policies' in stages:
            frozen = {}
            baseline = self.group('validation_policy_unguided', [dict(name='unguided', method='unguided')], k=32)['unguided']['summary']
            for value in ('joint', 'common'):
                for family, candidates in [('constant', constant_candidates(8)), ('hand_written', hand_written_candidates(8)),
                                            ('searched', simple_searched_candidates(8, seed=0))]:
                    cells = [dict(name=f'{value}_{family}_{c.name}', method='motif_dfm', timing='shared',
                                  value=value, gamma=20000.0, expr=c.expr, family=family) for c in candidates]
                    records = self.group(f'validation_policy_{value}_{family}', cells, k=32)
                    selection = select_best_policy([dict(name=c['name'], family=family, expr=c['expr'],
                                                        summary=records[c['name']]['summary']) for c in cells], baseline)
                    frozen[f'{value}_{family}'] = selection
                    winner = selection['winner']
                    winners.append(next(c for c in cells if c['name'] == winner['name']))
            save(self.out / 'frozen_policy_selection.json', frozen)
        if 'appendix' in stages:
            self.group('validation_appendix_fixed', supplementary())
        # This lock is written before any held-out results are evaluated.
        lock = dict(checkpoint_hashes=json.loads(self.manifest.read_text())['checkpoints'],
                    fixed_cells=core(), winners=winners, gamma=20000, test_seeds=[1501, 1502, 1503],
                    test_samples=self.args.test_samples, layouts=[asdict(s) for s in held_out_motif_specs()],
                    appendix_cells=supplementary(), appendix_test_seeds=[1401, 1402],
                    appendix_test_samples=self.args.appendix_samples, stages=stages)
        lock_path = self.out / 'holdout_lock.json'
        if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
            raise ValueError('Refusing to change a frozen holdout protocol')
        save(lock_path, lock)
        if 'holdout' in stages:
            for slot in range(len(self.ckpts)):
                for k in (16, 32):
                    self.group(f'test_checkpoint{slot}_K{k}', core()+winners, slot=slot, split='test', k=k)
            for k in (16, 32):
                self.combine(f'test_across_checkpoints_K{k}',
                             [f'test_checkpoint{slot}_K{k}' for slot in range(len(self.ckpts))])
        if 'transfer' in stages:
            for spec in held_out_motif_specs():
                self.group(f'transfer_{spec.name}_K32', core()+winners, split='test', spec=spec, k=32)
        if 'appendix_holdout' in stages:
            for slot in range(len(self.ckpts)):
                self.group(f'test_appendix_checkpoint{slot}', supplementary(), slot=slot, split='test',
                           n=self.args.appendix_samples, seeds=[1401, 1402])
            self.combine('test_appendix_across_checkpoints',
                         [f'test_appendix_checkpoint{slot}' for slot in range(len(self.ckpts))])
        save(self.out / 'progress.json', dict(status='complete', tasks=len(list((self.out/'tasks').glob('*.json'))),
                                             elapsed_seconds=time.time()-self.started))
        self.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--val-samples', type=int, default=512)
    parser.add_argument('--test-samples', type=int, default=1024)
    parser.add_argument('--appendix-samples', type=int, default=384)
    parser.add_argument('--stages', nargs='+', choices=['ablation', 'guidance', 'policies', 'appendix', 'holdout', 'transfer', 'appendix_holdout'],
                        default=['ablation', 'guidance', 'policies', 'appendix', 'holdout', 'transfer', 'appendix_holdout'])
    args = parser.parse_args()
    if 'holdout' in args.stages and 'policies' not in args.stages:
        parser.error('holdout requires policies in the same resumable protocol')
    if min(args.val_samples, args.test_samples, args.appendix_samples, args.batch_size, args.threads) < 1:
        parser.error('counts must be positive')
    args.checkpoints = [p.resolve() for p in args.checkpoints]
    args.out = args.out.resolve()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; launch with GPU access or explicitly select --device cpu')
    Suite(args).execute()


if __name__ == '__main__':
    main()
