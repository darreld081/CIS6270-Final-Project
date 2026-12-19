"""Original five-property MOG-DFM control and matched block-coupling ablations.

Uses the exact demonstration target from upstream. This is not a reproduction
of the paper's ten-target structural/docking study.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from native import ROOT,DEFAULT_ASSETS,load_model,read_splits,sha,save,sample,evaluate
from kernel import coupled_property_updates
from properties import PropertyScorers,PROPERTY_NAMES,DEMO_TARGET


def load_guidance(assets):
    path=assets/'flow_matching/utils/multi_guidance.py'
    tree=ast.parse(path.read_text())
    names=['generate_simplex_lattice_points','z_score_norm','guided_transition_scoring','adaptive_hypercone_filtering']
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    for node in nodes:
        if node.name=='guided_transition_scoring':
            node.args.kwonlyargs.append(ast.arg(arg='fixed_positions'))
            node.args.kw_defaults.append(ast.Constant(value=None))
            for statement in node.body:
                if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pos_indices' for t in statement.targets):
                    statement.value=ast.IfExp(test=ast.Compare(left=ast.Name(id='fixed_positions',ctx=ast.Load()),ops=[ast.IsNot()],comparators=[ast.Constant(None)]),
                                             body=ast.Name(id='fixed_positions',ctx=ast.Load()),orelse=statement.value)
    if {n.name for n in nodes}!=set(names):raise ValueError('Missing original MOG-DFM guidance functions')
    scope=dict(torch=torch,math=math,inspect=inspect)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    return scope


class Objective:
    def __init__(self,scorers,index):self.scorers=scorers;self.index=index
    def __call__(self,x):return self.scorers.score(x)[:,self.index]


@torch.inference_mode()
def generate(model,scorers,guidance,length,n,k,block,coupling,objectives,seed,batch_size,hypercone=True,lattice_cache=None):
    device=scorers.device;chunks=[];before=dict(scorers.stats);start=time.perf_counter()
    settings=SimpleNamespace(is_peptide=True,lambda_=1.,beta=1.,tau=.3,alpha_r=.5,eta=1.,Phi_min=math.radians(15),Phi_max=math.radians(75))
    importance=torch.tensor([1.,1.,1.,.5,.2],device=device)[objectives].tolist()
    # Reuse the exact original lattice distribution; cache by dimension.
    if lattice_cache is None:lattice_cache={}
    if len(objectives) not in lattice_cache:
        lattice_cache[len(objectives)]=guidance['generate_simplex_lattice_points'](len(objectives),64)
    lattice=lattice_cache[len(objectives)]
    scores=[Objective(scorers,i) for i in objectives]
    source_rng=torch.Generator(device=device).manual_seed(seed)
    positions_rng=torch.Generator(device=device).manual_seed(seed+100000)
    jumps_rng=torch.Generator(device=device).manual_seed(seed+200000)
    weights_rng=torch.Generator().manual_seed(seed+300000)
    stats=dict(denoiser_sequence_evaluations=0,position_evaluations=0,logical_property_sequence_evaluations=0,accepted_updates=0)
    for offset in range(0,n,batch_size):
        bs=min(batch_size,n-offset)
        x=torch.randint(4,24,(bs,length+2),device=device,generator=source_rng);x[:,0]=0;x[:,-1]=2
        w=lattice[int(torch.randint(len(lattice),(1,),generator=weights_rng))].to(device)
        phi=math.radians(45);ema=None
        for step in range(k):
            t=step/k
            probs=model(x=x,t=torch.full((bs,),t,device=device)).softmax(-1)
            stats['denoiser_sequence_evaluations']+=bs
            # The original property-guided solver leaves its final call unused.
            if step==k-1:continue
            chosen=torch.rand((bs,length),device=device,generator=positions_rng).argsort(1)[:,:block]+1
            flat_x=x.repeat_interleave(block,0)
            rates=(2*t/(1-t*t))*probs.repeat_interleave(block,0)
            guided,pos,candidates,improvement,delta=guidance['guided_transition_scoring'](
                flat_x,rates,w,scores,torch.tensor([t],device=device),importance,settings,fixed_positions=chosen.flatten())
            if hypercone:
                best,accepted,valid,phi,ema=guidance['adaptive_hypercone_filtering'](improvement,candidates,delta,w,phi,settings,ema)
            else:
                best=candidates.gather(1,delta.argmax(1,keepdim=True)).squeeze(1)
            idx=torch.arange(len(flat_x),device=device)
            good=best>=0
            intensity=torch.where(good,guided[idx,pos,best.clamp_min(0)],torch.zeros_like(best,dtype=guided.dtype))
            # Preserve upstream euler_sample's deliberate omission of dt here.
            probabilities=-torch.expm1(-intensity).reshape(bs,block).double()
            current=x.gather(1,chosen);proposals=torch.where(good,best,flat_x[idx,pos]).reshape(bs,block)
            if coupling=='common':
                nxt=coupled_property_updates(current,proposals,probabilities,generator=jumps_rng)
            else:
                take=torch.rand((bs,block),device=device,dtype=torch.float64,generator=jumps_rng)<probabilities
                nxt=torch.where(take,proposals,current)
            stats['accepted_updates']+=int((nxt!=current).sum())
            x.scatter_(1,chosen,nxt)
            stats['position_evaluations']+=bs*block
            stats['logical_property_sequence_evaluations']+=bs*block*24*len(objectives)
        chunks.append(x.cpu().numpy().astype(np.int8))
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    stats.update(elapsed_seconds=elapsed,ms_per_seq=elapsed*1000/n,
                 property_engine_delta={key:scorers.stats[key]-before[key] for key in before})
    return np.concatenate(chunks),stats


def plans():
    all_obj=list(range(5));out=[]
    arms=[dict(name='original_one_site',block=1,coupling='independent')]
    arms += [dict(name=f'block{b}_{c}',block=b,coupling=c) for b in (2,4) for c in ('independent','common')]
    for length in (8,12,16):
        for arm in arms:out.append(dict(length=length,steps=100,objectives=all_obj,objective_name='all_five',hypercone=True,**arm))
        out.append(dict(length=length,steps=100,objectives=all_obj,objective_name='all_five',name='native_unguided',block=0,coupling='independent',hypercone=True))
    for k in (16,32):
        for arm in arms:out.append(dict(length=12,steps=k,objectives=all_obj,objective_name='all_five',hypercone=True,**arm))
    for i in range(5):
        for label,subset in [(f'without_{PROPERTY_NAMES[i]}',[j for j in range(5) if j!=i]),(f'only_{PROPERTY_NAMES[i]}',[i])]:
            for arm in arms:out.append(dict(length=12,steps=100,objectives=subset,objective_name=label,hypercone=True,**arm))
    for arm in arms:out.append(dict(length=12,steps=100,objectives=all_obj,objective_name='no_hypercone',hypercone=False,**arm))
    return out


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    configuration=dict(protocol='five_property_common_blocks_v1',target_sequence=args.target,
        classifier_source_sha256=sha(args.assets/'models/peptide_classifiers.py'),
        esm_config_hashes={p.name:sha(p) for p in (args.assets/'esm_config').iterdir() if p.is_file()},
        property_names=PROPERTY_NAMES,source_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('kernel.py','native.py','properties.py','run_property_benchmark.py')},
        checkpoint_hashes={p.name:sha(p) for p in (args.assets/'classifier_ckpt').iterdir() if p.is_file()},
        native_checkpoint_sha256=sha(args.assets/'ckpt/peptide/cnn_epoch200_lr0.0001_embed512_hidden256_loss3.1051.ckpt'),
        guidance_source_sha256=sha(args.assets/'flow_matching/utils/multi_guidance.py'),plans=plans(),
        seeds=[2501,2502,2503,2504],samples_per_seed=args.samples_per_seed,batch_size=args.batch_size,
        score_microbatch=args.score_microbatch,device=args.device,torch=torch.__version__,TF32=False,
        study_scope='upstream demonstration target, five published objectives; not the ten-target structural/docking study',
        quirk_preservation=['last guided call is a no-op','jump probability excludes dt','original special-token candidate-index mask retained'])
    path=args.out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=configuration:
        if any((args.out/'tasks').glob('*.json')) or (args.out/'preflight.json').exists():
            raise ValueError('Run configuration changed after samples or preflight; use a new output directory')
        path.replace(args.out/f'pre_sampling_manifest_{time.time_ns()}.json')
    save(path,configuration)
    model=load_model(args.assets,args.device);splits,audit=read_splits(args.assets)
    scorer=PropertyScorers(args.assets,args.device,args.score_microbatch)
    scorer.set_target(args.target)
    parity=scorer.check_cached_parity(torch.tensor([splits['val'][0],splits['val'][0]],device=args.device))
    save(args.out/'scorer_parity.json',parity)
    guidance=load_guidance(args.assets);lattice_cache={};started=time.time();results={}
    # Validate the complete real-model path before committing to the full run.
    a,counts=generate(model,scorer,guidance,8,2,4,1,'independent',list(range(5)),9001,2,True,lattice_cache)
    b,_=generate(model,scorer,guidance,8,2,4,1,'common',list(range(5)),9001,2,True,lattice_cache)
    np.testing.assert_array_equal(a,b)
    block,_=generate(model,scorer,guidance,8,2,4,2,'common',list(range(5)),9002,2,True,lattice_cache)
    if not np.isfinite(scorer.score(torch.tensor(block,device=args.device)).cpu().numpy()).all():
        raise RuntimeError('Non-finite property score during preflight')
    save(args.out/'preflight.json',dict(status='passed',one_site_coupling_identity=True,
         matched_denoiser_count=counts['denoiser_sequence_evaluations'],two_site_common_completed=True))
    for plan in plans():
        records=[];score_arrays=[]
        tag=f'{plan["objective_name"]}_L{plan["length"]}_K{plan["steps"]}_{plan["name"]}'
        for seed in configuration['seeds']:
            task=dict(plan=plan,seed=seed,samples=args.samples_per_seed)
            ident=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()[:24]
            path=args.out/'tasks'/f'{ident}.json'
            if path.exists():
                cached=json.loads(path.read_text());records.append(cached['metrics']);score_arrays.extend(cached['scores']);continue
            print('START',tag,'seed',seed,flush=True)
            if plan['block']==0:
                spec=dict(name='unconditional',length=plan['length'],positions=[],targets=[])
                x,diag=sample(model,spec,args.samples_per_seed,plan['steps'],method='unguided',seed=seed,batch_size=args.batch_size,device=args.device)
            else:
                x,diag=generate(model,scorer,guidance,plan['length'],args.samples_per_seed,plan['steps'],plan['block'],plan['coupling'],plan['objectives'],seed,args.batch_size,plan['hypercone'],lattice_cache)
            scores=scorer.score(torch.tensor(x,device=args.device)).cpu().numpy()
            spec=dict(name='unconditional',length=plan['length'],positions=[],targets=[])
            metrics=evaluate(x,splits['test'],splits['train'],spec,seed)
            metrics.pop('hit_rate');metrics.pop('site_hit_rates')
            metrics.update(seed=seed,diagnostics=diag)
            metrics.update({name+'_mean':float(scores[:,i].mean()) for i,name in enumerate(PROPERTY_NAMES)})
            metrics['half_life_hours_mean']=float(np.power(10,scores[:,3]).mean())
            seqpath=args.out/'sequences'/f'{ident}.npy';seqpath.parent.mkdir(parents=True,exist_ok=True);np.save(seqpath,x)
            save(path,dict(task=task,metrics=metrics,scores=scores.tolist()))
            records.append(metrics);score_arrays.extend(scores.tolist())
            save(args.out/'progress.json',dict(status='running',last_task=task,completed_tasks=len(list((args.out/'tasks').glob('*.json'))),elapsed_seconds=time.time()-started))
            print('DONE',tag,dict(zip(PROPERTY_NAMES,scores.mean(0).tolist())),flush=True)
        summary={key:float(np.mean([r[key] for r in records])) for key,v in records[0].items() if isinstance(v,(int,float))}
        results[tag]=dict(plan=plan,summary=summary,per_run=records,scores=score_arrays)
        save(args.out/'results.json',results)
        report(args.out,results)
    save(args.out/'progress.json',dict(status='complete',tasks=len(list((args.out/'tasks').glob('*.json'))),elapsed_seconds=time.time()-started))
    report(args.out,results)


def report(out,results):
    cohorts={}
    for key,row in results.items():
        p=row['plan'];cohorts.setdefault((p['objective_name'],p['length'],p['steps']),[]).append((key,row))
    pareto={}
    for cohort in cohorts.values():
        scores=np.concatenate([r['scores'] for _,r in cohort])
        indices=cohort[0][1]['plan']['objectives'];active=scores[:,indices]
        dominated=np.zeros(len(active),dtype=bool)
        for start in range(0,len(active),64):
            chunk=active[start:start+64]
            dominates=(active[None,:,:]>=chunk[:,None,:]).all(-1)&(active[None,:,:]>chunk[:,None,:]).any(-1)
            dominated[start:start+len(chunk)]=dominates.any(1)
        offset=0
        for key,row in cohort:
            n=len(row['scores']);pareto[key]=float((~dominated[offset:offset+n]).mean());offset+=n
    save(out/'pareto_fractions.json',pareto)
    lines=['# Five-property MOG-DFM common-coupling benchmark','',
           'Official demonstration target; predicted properties only. No binding or safety assay, structural validation, or ten-target reproduction is claimed.',
           'Complete only when progress.json reports complete. Each full configuration uses 100 samples (4 seed blocks x 25).', '',
           '| Setting | Anti-hemolysis | Non-fouling | Solubility | Half-life (hours) | Affinity | Diversity |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for key,value in results.items():
        s=value['summary'];lines.append(f'| {key} | {s["anti_hemolysis_mean"]:.4f} | {s["nonfouling_mean"]:.4f} | {s["solubility_mean"]:.4f} | {s["half_life_hours_mean"]:.3f} | {s["affinity_mean"]:.4f} | {s["diversity"]:.4f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/peptide_common_properties')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--target',default=DEMO_TARGET)
    parser.add_argument('--samples-per-seed',type=int,default=25)
    parser.add_argument('--batch-size',type=int,default=5)
    parser.add_argument('--score-microbatch',type=int,default=32)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    run(args)


if __name__=='__main__':main()
