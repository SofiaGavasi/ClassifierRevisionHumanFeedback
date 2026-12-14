"""Identity-support and class-prior shifts, with unchanged binary label semantics.

Train and validation always use disjoint original training rows; test uses only
original test rows. A prior of None targets the original eligible source population's class ratio.
"""
import numpy as np
from application_mnist.data.pipeline import BinaryTask
from application_mnist.data.features import FeatureSpec
from application_mnist.experiments.rule_failure import _assemble


def _digits(values):
    if values is None:
        return None
    if not values or any(int(v) != v or not 0 <= v <= 9 for v in values):
        raise ValueError('Digit supports must be nonempty subsets of 0..9')
    return set(map(int, values))


def digit_supports(task, *, train_digits=None, evaluation_digits=None, val_digits=None,
                   test_digits=None, exclude_train_digits=()):
    universe = ({task.positive_digit, task.negative_digit} if task.kind == 'pair'
                else set(task.digits or range(10)))
    train = universe if train_digits is None else _digits(train_digits)
    excluded = set(exclude_train_digits)
    if excluded - set(range(10)):
        raise ValueError('Invalid excluded training digits')
    # For one-vs-rest, the positive identity must remain available.
    if task.kind == 'digit':
        excluded.discard(task.positive_digit)
    train = train - excluded
    evaluation = universe if evaluation_digits is None else _digits(evaluation_digits)
    val = evaluation if val_digits is None else _digits(val_digits)
    test = evaluation if test_digits is None else _digits(test_digits)
    def label(d):
        return (d % 2 == (task.positive_parity == 'odd')) if task.kind == 'parity' else d == task.positive_digit
    for name, support in [('train',train),('val',val),('test',test)]:
        if not support <= universe or {label(d) for d in support} != {False, True}:
            raise ValueError(f'{name} support must belong to task and contain both binary classes: {sorted(support)}')
    return tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test))


def _choose(pool, limit, prior, rng, *, unseen=None, unseen_fraction=None):
    y = pool['labels']; counts = np.bincount(y, minlength=2)
    if min(counts) == 0:
        raise ValueError('Insufficient examples: both classes are required in each split')
    if limit is None:
        limit = len(y)
    if int(limit) != limit or limit < 2:
        raise ValueError('Split limits must be integers >=2')
    if prior is None:
        prior = float(y.mean())
    if not 0 < prior < 1:
        raise ValueError('Positive fraction must lie strictly between 0 and 1, or be None')
    if unseen_fraction is None:
        fractions = (None, None)
    elif np.isscalar(unseen_fraction):
        fractions = (float(unseen_fraction),)*2
    else:
        fractions = tuple(unseen_fraction)
        if len(fractions)!=2: raise ValueError('Unseen fraction needs (negative, positive) entries')
    if unseen is None:
        unseen=np.zeros(len(y),dtype=bool)
    buckets=[]
    for c,q in enumerate(fractions):
        if q is None:
            buckets.append((np.flatnonzero(y==c),None)); continue
        if not 0<=q<=1: raise ValueError('Unseen fractions must lie in [0,1] or be None')
        seen_ids=np.flatnonzero((y==c)&~unseen); new_ids=np.flatnonzero((y==c)&unseen)
        if (q>0 and not len(new_ids)) or (q<1 and not len(seen_ids)):
            raise ValueError(f'Class {c} cannot supply the requested unseen fraction {q}')
        buckets.append((seen_ids,new_ids))
    # Largest feasible sample without replacement. Balance is exact when
    # requested; other class/identity fractions are respected up to rounding.
    start=min(int(limit),len(y))
    for n in range(start,1,-1):
        if prior==.5 and n%2: continue
        pos=max(1,min(n-1,round(n*prior)))
        allocation=[]
        for c,k in [(0,n-pos),(1,pos)]:
            seen_ids,new_ids=buckets[c];q=fractions[c]
            if q is None:
                allocation.append((seen_ids,k))
            else:
                new=round(k*q)
                allocation.extend([(seen_ids,k-new),(new_ids,new)])
        if all(len(ids)>=k for ids,k in allocation):
            idx=np.sort(np.concatenate([rng.choice(ids,size=k,replace=False) for ids,k in allocation]))
            return {k:v[idx] for k,v in pool.items()}
    raise ValueError('No feasible two-class sample for requested proportions')


def domain_shift_data(raw, *, task, grid=7, threshold=.2, train_limit=1600,
                      val_limit=400, test_limit=400, seed=10,
                      train_digits=None, evaluation_digits=None, val_digits=None,
                      test_digits=None, exclude_train_digits=(),
                      train_positive_fraction=None, evaluation_positive_fraction=None,
                      val_positive_fraction='evaluation', test_positive_fraction='evaluation',
                      evaluation_unseen_fraction=None, val_unseen_fraction='evaluation', test_unseen_fraction='evaluation',
                      validation_reserve_fraction=None, name='domain_shift'):
    """Independent support and class prevalence controls; limits are post-split caps.

    All eligible digit identities are randomly partitioned at the same reserve
    fraction before filtering train/val supports. This avoids overrepresenting
    validation-only identities simply because their source rows were not reserved. Requested prevalence is maintained
    to integer rounding; counts may be reduced by available class supply.
    Unseen fractions may be scalar or (negative, positive) tuples, with None
    leaving that class unconstrained. Unseen means outside training support.
    """
    train, val, test = digit_supports(task, train_digits=train_digits,
        evaluation_digits=evaluation_digits, val_digits=val_digits, test_digits=test_digits,
        exclude_train_digits=exclude_train_digits)
    reserve = validation_reserve_fraction
    if reserve is None:
        reserve = val_limit / (train_limit + val_limit)
    if not 0 < reserve < 1:
        raise ValueError('validation_reserve_fraction must be in (0,1)')
    rng = np.random.default_rng(seed)
    source = np.asarray(raw['train_labels'])
    train_ids, val_ids = [], []
    for d in sorted(set(train)|set(val)):
        ids = rng.permutation(np.flatnonzero(source == d))
        if len(ids)<2:
            if d in train and d in val: raise ValueError(f'Need two source rows for shared digit {d}')
            if d in train: train_ids.extend(ids)
            if d in val: val_ids.extend(ids)
            continue
        k=max(1,min(len(ids)-1,round(len(ids)*reserve)))
        if d in val: val_ids.extend(ids[:k])
        if d in train: train_ids.extend(ids[k:])
    def pool(split, ids):
        original = 'test' if split=='test' else 'train'
        ids = np.asarray(sorted(ids),dtype=int)
        images = raw[f'{original}_images'][ids]; digits = raw[f'{original}_labels'][ids]
        # The task label mapping is identical in all splits; only support varies.
        selected = task.select(images, digits)
        selected['source_indices'] = ids[selected['source_indices']].astype(np.int32)
        return selected
    vp = evaluation_positive_fraction if val_positive_fraction=='evaluation' else val_positive_fraction
    tp = evaluation_positive_fraction if test_positive_fraction=='evaluation' else test_positive_fraction
    limits = dict(train=train_limit,val=val_limit,test=test_limit)
    priors = dict(train=train_positive_fraction,val=vp,test=tp)
    test_ids = np.flatnonzero(np.isin(raw['test_labels'], test))
    pools = dict(train=pool('train',train_ids), val=pool('val',val_ids),test=pool('test',test_ids))
    # None targets the original eligible source population, not accidental
    # rounding in the reserved subset. Natural proportions are binary priors;
    # within each class, identities are sampled without replacement.
    def natural(s,support):
        labels=np.asarray(raw['test_labels' if s=='test' else 'train_labels'])
        labels=labels[np.isin(labels,support)]
        positive=(labels%2==(task.positive_parity=='odd')) if task.kind=='parity' else labels==task.positive_digit
        if len(labels)==0 or not 0<positive.mean()<1: raise ValueError('Missing source class')
        return float(positive.mean())
    targets={s: natural(s,support) if priors[s] is None else priors[s] for s,support in [('train',train),('val',val),('test',test)]}
    # Fractions refer to structurally unseen identities (outside allowed training
    # support), within each binary class. None leaves identity mixture natural.
    unseen_targets=dict(train=None,
        val=evaluation_unseen_fraction if isinstance(val_unseen_fraction,str) and val_unseen_fraction=='evaluation' else val_unseen_fraction,
        test=evaluation_unseen_fraction if isinstance(test_unseen_fraction,str) and test_unseen_fraction=='evaluation' else test_unseen_fraction)
    splits = {s:_choose(pools[s],limits[s],targets[s],np.random.default_rng(seed+101+i),
              unseen=~np.isin(pools[s]['digit_labels'],train),unseen_fraction=unseen_targets[s])
              for i,s in enumerate(('train','val','test'))}
    details = dict(description=f'{name}: {task.name}; train digits {train}, validation {val}, test {test}',
                   train_digits=list(train),val_digits=list(val),test_digits=list(test),
                   unseen_digits=sorted(set(test)-set(train)),shared_test_digits=sorted(set(test)&set(train)),
                   requested_positive_fraction=priors,effective_positive_fraction=targets,requested_unseen_fraction=unseen_targets,requested_limits=limits,validation_reserve_fraction=reserve,
                   warning='Controlled support/prior shift; not evidence of a particular faulty learned rule.')
    observed_train=sorted(set(map(int,splits['train']['digit_labels'])))
    details['observed_train_digits']=observed_train
    for s,part in splits.items():
        details.setdefault('realized',{})[s]=dict(total=len(part['labels']),positive_fraction=float(part['labels'].mean()),
            digit_counts={str(d):int((part['digit_labels']==d).sum()) for d in range(10)},
            unseen_fraction=float(np.mean(~np.isin(part['digit_labels'],train))),
            observed_unseen_fraction=float(np.mean(~np.isin(part['digit_labels'],observed_train))),
            unseen_fraction_by_class={str(c):float(np.mean(~np.isin(part['digit_labels'][part['labels']==c],train))) for c in (0,1)})
    data = _assemble(splits,FeatureSpec(grid_size=grid,threshold=threshold),task,seed,name,details)
    data['metadata']['task_name']=task.name
    for s,part in splits.items():
        data['metadata']['splits'][s].update(positive=int(part['labels'].sum()),negative=int((part['labels']==0).sum()))
    return data


def domain_shift_conditions():
    """Editable dictionaries shared by notebooks 09 and 10; task-specific applicability."""
    parity=['parity']; digit=['digit']; all_tasks=['parity','digit','pair']
    def condition(name, kinds, **kwargs):
        return dict(name=name,kind='domain_shift',task_kinds=kinds,**kwargs)
    return [
        condition('parity_disjoint',parity,train_digits=(0,1,2,3),evaluation_digits=(4,5,6,7,8,9),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('parity_partial_overlap',parity,train_digits=(0,1,2,3),evaluation_digits=(2,3,4,5,6,7,8,9),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('parity_expand_all',parity,train_digits=(0,1,2,3),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('parity_expand_25pct_unseen',parity,train_digits=(0,1,2,3),train_positive_fraction=.5,evaluation_positive_fraction=.5,evaluation_unseen_fraction=.25),
        condition('parity_expand_75pct_unseen',parity,train_digits=(0,1,2,3),train_positive_fraction=.5,evaluation_positive_fraction=.5,evaluation_unseen_fraction=.75),
        condition('parity_mild_expand',parity,train_digits=(0,1,2,3,4,5,6,7),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('parity_seen_control',parity,train_digits=(0,1,2,3),evaluation_digits=(0,1,2,3),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('digit_missing_negatives_balanced',digit,exclude_train_digits=(8,9),train_positive_fraction=.5,evaluation_positive_fraction=.5),
        condition('digit_missing_negatives_25pct_unseen',digit,exclude_train_digits=(8,9),train_positive_fraction=.5,evaluation_positive_fraction=.5,evaluation_unseen_fraction=(.25,0.)),
        condition('digit_missing_negatives_natural',digit,exclude_train_digits=(8,9)),
        condition('digit_missing_negatives_balanced_to_natural',digit,exclude_train_digits=(8,9),train_positive_fraction=.5),
        condition('digit_missing_negatives_rare_positive',digit,exclude_train_digits=(8,9),train_positive_fraction=.1,evaluation_positive_fraction=.5),
        condition('prior_balanced_to_rare',all_tasks,train_positive_fraction=.5,evaluation_positive_fraction=.1),
        condition('prior_rare_to_balanced',all_tasks,train_positive_fraction=.1,evaluation_positive_fraction=.5),
        condition('prior_imbalanced_control',all_tasks,train_positive_fraction=.1,evaluation_positive_fraction=.1),
        condition('balanced_control',all_tasks,train_positive_fraction=.5,evaluation_positive_fraction=.5),
    ]


def domain_sweep_plan(*, tasks, conditions, grids, representations, trees, seeds,
                      threshold=.2,train_limit=1600,val_limit=400,test_limit=400,
                      concept_settings=None, search=None):
    """One stable, uniquely named member per applicable full configuration."""
    from dataclasses import asdict
    from itertools import product
    from application_mnist.experiments.run_groups import member_name
    search = dict(search or {})
    if len({c['name'] for c in conditions}) != len(conditions):
        raise ValueError('Condition names must be unique')
    plan=[]
    for task,condition,grid,rep,tree,seed in product(tasks,conditions,grids,representations,trees,seeds):
        if condition['kind']!='domain_shift': raise ValueError('Expected domain_shift conditions')
        if task.kind not in condition.get('task_kinds',['pair','digit','parity']): continue
        opts={k:v for k,v in condition.items() if k not in ('kind','name','task_kinds')}
        # Fail early for malformed or inapplicable explicit supports; never silently relabel.
        digit_supports(task, **{k:v for k,v in opts.items() if k in ('train_digits','evaluation_digits','val_digits','test_digits','exclude_train_digits')})
        cfg=dict(version='domain_shift_v1',task=asdict(task),condition=condition,grid=grid,
                 representation=rep,tree=tree,seed=seed,threshold=threshold,
                 train_limit=train_limit,val_limit=val_limit,test_limit=test_limit,
                 concept_settings=concept_settings or {},search=search)
        mid=member_name(f"10_{condition['name']}_{task.name}_g{grid}_{rep}_{tree['name']}_s{seed}",cfg)
        plan.append(dict(member=mid,**cfg))
    if len({p['member'] for p in plan})!=len(plan): raise ValueError('Duplicate configurations in plan')
    return plan


def prepare_domain_member(raw, config):
    condition=config['condition']
    options={k:v for k,v in condition.items() if k not in ('kind','name','task_kinds')}
    return domain_shift_data(raw, task=BinaryTask(**config['task']),grid=config['grid'],
        threshold=config['threshold'],seed=config['seed'],train_limit=config['train_limit'],
        val_limit=config['val_limit'],test_limit=config['test_limit'],name=condition['name'],**options)


def run_domain_sweep(raw, group, plan, *, force=False, runner=None):
    """Generate and persist each model + revision search under one frontend group.

    Complete members are reused. Build each member in a sibling temporary folder;
    publish only after validation. A failed rerun never destroys a completed member.
    `runner` is injectable for controlled tests; production uses the original SDD runner.
    """
    import json, os, shutil, tempfile
    from pathlib import Path
    import pandas as pd
    from application_mnist.experiments.run_groups import is_group, complete_member
    from application_mnist.experiments.rule_failure import run_failure_experiment
    from application_mnist.experiments.revision_generalization.runner import load_tables
    from application_mnist.data.representations import prepare_representation
    from application_mnist.decision_tree.training import TreeSettings, fit_tree
    runner=runner or run_failure_experiment
    group=Path(group)
    if not is_group(group): raise ValueError('Call ensure_group first')
    rows=[]
    for i,cfg in enumerate(plan,1):
        dest=group/'runs'/cfg['member']
        row=dict(member=cfg['member'],condition=cfg['condition']['name'],task=BinaryTask(**cfg['task']).name,
                 grid=cfg['grid'],representation=cfg['representation'],tree=cfg['tree']['name'],seed=cfg['seed'])
        print(f'[{i}/{len(plan)}] {cfg["member"]}',flush=True)
        try:
            if not complete_member(dest) or force:
                with tempfile.TemporaryDirectory(prefix='.build_',dir=group) as temporary:
                    staging=Path(temporary)/'member'
                    data=prepare_domain_member(raw,cfg)
                    data=prepare_representation(data,cfg['representation'],staging/'concept_patterns',cfg['concept_settings'])
                    tree=cfg['tree']
                    model=fit_tree(data,TreeSettings(max_depth=tree['max_depth'],min_samples_leaf=tree['min_leaf'],seed=cfg['seed']))
                    runner(data,staging,model_name=tree['name'],max_depth=tree['max_depth'],min_leaf=tree['min_leaf'],
                           seed=cfg['seed'],representation=cfg['representation'],saved_model=model,**cfg['search'])
                    if not complete_member(staging): raise RuntimeError('Incomplete member; not publishing')
                    (staging/'domain_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
                    backup=Path(temporary)/'previous'
                    if dest.exists(): os.replace(dest,backup)
                    try: os.replace(staging,dest)
                    except Exception:
                        if backup.exists(): os.replace(backup,dest)
                        raise
                    # TemporaryDirectory cleans backup after successful publish.
            models,mistakes,revisions=load_tables(dest)
            row.update(status='ok',**{k:models.iloc[0][k] for k in ('train_accuracy','val_accuracy','test_accuracy','train_balanced_accuracy','val_balanced_accuracy','test_balanced_accuracy','n_mistakes')})
            details=json.loads((dest/'settings.json').read_text())['scenario_details']
            for s,record in details['realized'].items():
                row.update({f'{s}_size':record['total'],f'{s}_positive_fraction':record['positive_fraction'],f'{s}_unseen_fraction':record['unseen_fraction']})
            test=revisions[revisions.evaluation_split=='test']
            row['feedback_with_candidates']=int((mistakes.distinct_revisions.fillna(0)>0).sum())
            row['complete_searches']=int(mistakes.enumeration_complete.astype(str).str.lower().eq('true').sum())
            row['feedback_with_positive_gain']=int((test.groupby('mistake_index').net_gain.max()>0).sum())
            row['fraction_feedback_positive']=row['feedback_with_positive_gain']/len(mistakes) if len(mistakes) else np.nan
        except Exception as exc:
            row.update(status='error',message=f'{type(exc).__name__}: {exc}')
            print(row['message'],flush=True)
        rows.append(row)
        # Distinct plans may share the same group without overwriting summaries.
        from application_mnist.experiments.run_groups import member_name
        report=group/(member_name('10_summary',plan)+'.csv')
        temp=report.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(temp,index=False); temp.replace(report)
    return pd.DataFrame(rows)
