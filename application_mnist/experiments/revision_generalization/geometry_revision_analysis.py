"""Postprocessing for MNIST unary revision experiments.

No new model training for revision search. Geometry is computed from unlabeled
training Boolean vectors and a reconstructed *original* decision tree.
Label-dependent outcomes come only from the saved evaluation CSVs and are
handled separately. Designed to be placed beside the experiment notebooks.
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from application_mnist.data.features import FeatureSpec
from application_mnist.data.pipeline import BinaryTask, prepare_dataset
from application_mnist.decision_tree.training import TreeSettings, fit_tree

KEY = ['model_id', 'mistake_index', 'candidate_index']
GROUP = ['model_id', 'mistake_index']


def number(df, column, default=np.nan):
    if column in df:
        return pd.to_numeric(df[column], errors='coerce')
    return pd.Series(default, index=df.index, dtype=float)


def one_row_per_candidate(models, mistakes, revisions):
    """Merge val and test effects, not their labels, into one candidate table."""
    if revisions.empty:
        raise ValueError('revisions.csv is empty')
    rows = revisions.copy()
    for key in KEY:
        if key not in rows:
            raise ValueError(f'Missing revision key: {key}')
    if rows.duplicated(KEY + ['evaluation_split']).any():
        raise ValueError('Duplicate (model, mistake, candidate, split) found')
    base = rows.drop(columns=[c for c in [
        'evaluation_split', 'n_evaluated', 'baseline_accuracy', 'corrections',
        'new_errors', 'changed', 'net_gain', 'accuracy_change',
        'revision_precision', 'revision_reach', 'reason_coverage'
    ] if c in rows]).drop_duplicates(KEY)
    effects = ['n_evaluated', 'corrections', 'new_errors', 'changed', 'net_gain',
               'revision_reach', 'revision_precision', 'reason_coverage']
    for split in ['train', 'val', 'test']:
        part = rows[rows['evaluation_split'] == split][KEY + [c for c in effects if c in rows]].copy()
        part = part.rename(columns={c: f'{split}_{c}' for c in effects if c in part})
        base = base.merge(part, how='left', on=KEY, validate='one_to_one')
    attrs = [c for c in ['model_id', 'task', 'grid', 'threshold', 'tree', 'min_leaf',
              'requested_depth', 'actual_depth', 'used_variables', 'leaves',
              'sdd_elements', 'val_accuracy', 'test_accuracy', 'seed', 'status'] if c in models]
    attrs = models[attrs].copy().rename(columns={'status':'model_status'})
    for c in ['task', 'grid', 'threshold', 'tree', 'seed']:
        if c in base and c in attrs:
            attrs = attrs.drop(columns=c)
    base = base.merge(attrs, on='model_id', validate='many_to_one', how='left')
    if not mistakes.empty:
        meta = mistakes[GROUP + [c for c in ['status', 'enumeration_complete',
                                'nearest_distance', 'reason_count',
                                'distinct_revisions'] if c in mistakes]].copy()
        meta = meta.rename(columns={c:f'mistake_{c}' for c in meta if c not in GROUP})
        base = base.merge(meta, on=GROUP, how='left', validate='many_to_one')
    base['tree_config'] = (base['tree'].astype(str) + ' (depth=' +
            base['requested_depth'].fillna('None').astype(str) + ', leaf=' +
            base['min_leaf'].astype('Int64').astype(str) + ')')
    for split in ['val','test']:
        gain = f'{split}_net_gain'
        if gain in base:
            base[f'{split}_beneficial'] = number(base,gain) > 0
    return base


def parse_reason(value):
    if isinstance(value, str):
        try:
            reason = json.loads(value)
        except json.JSONDecodeError:
            reason = ast.literal_eval(value)
    else:
        reason = value
    if reason is None or (isinstance(reason,float) and np.isnan(reason)):
        raise ValueError('Missing weakened reason; geometry cannot run')
    return tuple(sorted((int(i),int(v)) for i,v in reason))


def reason_mask(X, reason):
    m = np.ones(len(X),dtype=bool)
    for i, v in reason:
        if not (0 <= i < X.shape[1]):
            raise ValueError(f'Feature {i} outside Boolean grid')
        m &= (X[:,i] == v)
    return m


def config_index(model_id):
    match = re.search(r'_(\d+)_s\d+$', str(model_id))
    if not match:
        raise ValueError(f'Cannot reconstruct tree index from model_id: {model_id}')
    return int(match.group(1))


def get_task(settings, name):
    for options in settings['tasks']:
        opts = dict(options)
        if opts.get('digits') is not None:
            opts['digits'] = tuple(opts['digits'])
        task = BinaryTask(**opts)
        if task.name == name:
            return task
    raise ValueError(f'Task {name} not in settings.json')


def reconstruct(model_row, settings, raw):
    """Recreate original training data/tree, verify CSV accuracy before geometry."""
    idx = config_index(model_row['model_id'])
    configs = settings['trees']
    if idx >= len(configs):
        raise ValueError(f'Tree index {idx} beyond settings trees')
    conf = configs[idx]
    task = get_task(settings, model_row['task'])
    mode = settings.get('representation', 'pixels')
    if mode != 'pixels':
        from application_mnist.data.pipeline import load_prepared
        directory = Path(settings['prepared_directory'])
        key = f"{task.name}_g{int(model_row['grid'])}_t{float(model_row['threshold']):g}_{mode}.npz"
        data = load_prepared(directory / key)
    else:
        data = prepare_dataset(raw, task=task,
           features=FeatureSpec(grid_size=int(model_row['grid']), threshold=float(model_row['threshold'])),
           train_limit=settings.get('train_limit'), test_limit=settings.get('test_limit'),
           val_fraction=float(settings.get('val_fraction',0.2)), seed=int(settings['seed']))
    tree = fit_tree(data, TreeSettings(
        max_depth=conf.get('max_depth'),
        min_samples_leaf=int(conf.get('min_samples_leaf',1)),
        criterion=conf.get('criterion','gini'),
        ccp_alpha=float(conf.get('ccp_alpha',0.0)),
        seed=int(conf.get('seed',settings['seed'])),
    ))
    if tree.get_depth()!=int(model_row['actual_depth']):
        raise AssertionError('Reconstructed tree depth differs from CSV')
    if tree.get_n_leaves()!=int(model_row['leaves']):
        raise AssertionError('Reconstructed tree leaves differ from CSV')
    for split in ['train','val','test']:
        accuracy = float((tree.predict(data[f'{split}_features']) == data[f'{split}_labels']).mean())
        saved = model_row.get(f'{split}_accuracy',np.nan)
        if pd.notna(saved) and not np.isclose(accuracy,float(saved),atol=1e-10):
            raise AssertionError(f'Accuracy mismatch for {model_row["model_id"]} {split}: {accuracy} vs {saved}')
    return data, tree


def leaf_paths(tree):
    """Extract exact Boolean path cubes (including repeated-feature consistency)."""
    t = tree.tree_
    paths = {0:[],1:[]}
    stack=[(0,{})]
    while stack:
        node, conditions=stack.pop()
        if t.children_left[node]==t.children_right[node]:
            label=int(np.argmax(t.value[node][0]))
            paths[label].append(tuple(sorted(conditions.items())))
            continue
        i=int(t.feature[node]); threshold=float(t.threshold[node])
        if not (0<=threshold<1):
            raise ValueError(f'Expected Boolean feature threshold between 0 and 1; got {threshold}')
        for branch,value in [(t.children_left[node],0),(t.children_right[node],1)]:
            if i in conditions and conditions[i] != value:
                continue
            nxt=dict(conditions); nxt[i]=value
            stack.append((int(branch),nxt))
    return paths


def exact_target_distance(X, paths, target):
    """Exact Hamming distance from binary X to target-class region of a tree."""
    options=paths[int(target)]
    if not options:
        return np.full(len(X),np.nan)
    best=np.full(len(X), X.shape[1]+1, dtype=int)
    for path in options:
        if not path:
            return np.zeros(len(X),dtype=float)
        fs=np.fromiter((i for i,v in path),dtype=int)
        vs=np.fromiter((v for i,v in path),dtype=np.uint8)
        mismatches=np.count_nonzero(X[:,fs]!=vs,axis=1)
        np.minimum(best,mismatches,out=best)
    return best.astype(float)


def sample_pairwise_coherence(X, rng, limit=32):
    if len(X)<2:
        return np.nan
    ids = rng.choice(len(X),size=min(limit,len(X)),replace=False)
    distance = cdist(X[ids].astype(bool),X[ids].astype(bool),'hamming')
    ii,jj=np.triu_indices(len(ids),k=1)
    return float(distance[ii,jj].mean())


def precompute_density(X, seed=13, refs=256):
    """Unlabeled proxy: nearest Hamming distance to an independent sample of train vectors."""
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(X),size=min(refs,len(X)),replace=False)
    distances=cdist(X.astype(bool),X[idx].astype(bool),'hamming')
    # Exclude exact self matches when the row happens to be in the reference sample.
    for j,i in enumerate(idx):
        if len(idx)>1:
            distances[i,j]=np.inf
    return np.min(distances,axis=1)


def geometry_for_model(model_row, model_revisions, settings, raw, seed=17, save_masks=False, masks_dir=None):
    data, tree = reconstruct(model_row,settings,raw)
    X = np.asarray(data['train_features'],dtype=np.uint8)
    original=tree.predict(X).astype(np.uint8)
    paths=leaf_paths(tree)
    boundary={y:exact_target_distance(X,paths,y) for y in [0,1]}
    density=precompute_density(X,seed=seed)
    patterns, inverse, counts=np.unique(X,axis=0,return_inverse=True,return_counts=True)
    exact_frequency=counts[inverse]
    rng=np.random.default_rng(seed)
    mask_rows=[]; summaries=[]
    for (model_id,mistake_index), part in model_revisions.groupby(GROUP,sort=False):
        row0=part.iloc[0]
        desired=int(row0['desired_label'])
        feedback_split=str(row0['feedback_split'])
        i=int(mistake_index)
        Xfeedback=data[f'{feedback_split}_features']
        if not (0 <= i < len(Xfeedback)):
            raise IndexError(f'Feedback mistake {i} outside {feedback_split}')
        omega = Xfeedback[i]
        if 'source_index' in row0 and pd.notna(row0['source_index']):
            actual_source=int(data[f'{feedback_split}_source_indices'][i])
            if actual_source!=int(row0['source_index']):
                raise AssertionError('Feedback source index does not match reconstructed dataset')
        # If feedback image happens to occur in the training split, remove that index.
        is_fb_train=(feedback_split=='train')
        mask_group=[]; reason_group=[]
        for _,rev in part.iterrows():
            rho=parse_reason(rev['weakened_reason'])
            if not reason_mask(omega[None,:],rho)[0]:
                raise AssertionError('Candidate does not cover feedback image')
            applies=reason_mask(X,rho)
            changed=applies & (original!=desired)
            if is_fb_train:
                changed[i]=False
            indices=np.flatnonzero(changed)
            ratio=len(indices)/(len(X)-(1 if is_fb_train else 0))
            distance_to_feedback = (np.count_nonzero(X[indices]!=omega,axis=1) / X.shape[1]) if len(indices) else []
            diff_boundary = boundary[desired][indices]
            # Exact pattern counts from train data; this is unlabeled support, not class support.
            summary = dict(
                model_id=model_id,mistake_index=i,candidate_index=int(rev['candidate_index']),
                train_unlabeled_reach=ratio,
                train_changed=len(indices),
                literal_count=len(rho),
                locality_mean=float(np.mean(distance_to_feedback)) if len(indices) else np.nan,
                locality_median=float(np.median(distance_to_feedback)) if len(indices) else np.nan,
                boundary_mean=float(np.mean(diff_boundary)) if len(indices) else np.nan,
                boundary_min=float(np.min(diff_boundary)) if len(indices) else np.nan,
                density_nearest_mean=float(np.mean(density[indices])) if len(indices) else np.nan,
                pattern_frequency_mean=float(np.mean(exact_frequency[indices])) if len(indices) else np.nan,
                changed_coherence=sample_pairwise_coherence(X[indices],rng) if len(indices)>1 else np.nan,
            )
            summaries.append(summary)
            mask_group.append(changed)
            reason_group.append(frozenset(rho))
            if save_masks:
                mask_rows.append(dict(model_id=model_id,mistake_index=i,
                      candidate_index=int(rev['candidate_index']),
                      train_changed_indices=indices.tolist()))
        # Each candidate of the same mistake can be compared on the SAME unlabeled set.
        allmasks=np.asarray(mask_group,dtype=bool)
        for k,r in enumerate(summaries[-len(part):]):
            similarity=[]; nested=0; identical=0
            for j in range(len(part)):
                if j==k:
                    continue
                intersection=np.count_nonzero(allmasks[k]&allmasks[j])
                union=np.count_nonzero(allmasks[k]|allmasks[j])
                similarity.append(intersection/union if union else 1.0)
                if allmasks[k].shape==allmasks[j].shape and np.array_equal(allmasks[k],allmasks[j]):
                    identical += 1
                if reason_group[k] < reason_group[j] or reason_group[j] < reason_group[k]:
                    nested += 1
                    # Check logical nesting of revision effect on the unlabeled data.
                    if reason_group[k] < reason_group[j]:
                        assert not np.any(allmasks[j]&~allmasks[k])
                    else:
                        assert not np.any(allmasks[k]&~allmasks[j])
            r['max_overlap']=max(similarity) if similarity else np.nan
            r['mean_overlap']=float(np.mean(similarity)) if similarity else np.nan
            r['min_overlap']=min(similarity) if similarity else np.nan
            r['identical_regions']=identical
            r['n_nested_alternatives']=nested
            r['candidate_diversity']=1-r['mean_overlap'] if similarity else np.nan
            r['n_alternatives']=len(part)
    return pd.DataFrame(summaries),mask_rows


def compute_geometry(models, candidates, settings, raw, max_models=None, max_rows=None,
                     save_masks=False, masks_dir=None, seed=17):
    """Sample whole models (not arbitrary candidates), preserving paired alternatives."""
    usable=models[models['status']=='ok'].copy()
    ids=sorted(set(usable['model_id'])&set(candidates['model_id']))
    if max_models is not None and len(ids)>max_models:
        # Balanced round-robin sampling by task, independent of validation/test outcomes.
        by_task={t:sorted(usable.loc[(usable.task==t)&(usable.model_id.isin(ids)),'model_id'])
                 for t in usable.loc[usable.model_id.isin(ids),'task'].unique()}
        sampled=[]; rng=np.random.default_rng(seed)
        for k in by_task:
            rng.shuffle(by_task[k])
        while len(sampled)<max_models and any(by_task.values()):
            for task in sorted(by_task):
                if by_task[task] and len(sampled)<max_models:
                    sampled.append(by_task[task].pop())
        ids=sampled
    if max_rows is not None:
        new=[]; total=0
        for mid in ids:
            num=int(np.count_nonzero(candidates.model_id==mid))
            if total+num<=max_rows or not new:
                new.append(mid);total+=num
        ids=new
    print(f'Geometry: {len(ids)} models, {candidates.model_id.isin(ids).sum()} candidate rows')
    chunks=[]; saved=[]; failed=[]
    for i,mid in enumerate(ids,1):
        row=usable[usable.model_id==mid].iloc[0]
        try:
            sub, masks=geometry_for_model(row,candidates[candidates.model_id==mid],settings,raw,seed=seed+i,save_masks=save_masks)
            chunks.append(sub); saved.extend(masks)
            print(f'  {i}/{len(ids)} {mid}: {len(sub)} candidates',flush=True)
        except Exception as exc:
            failed.append((mid,str(exc)))
            print(f'  {mid}: FAILED ({exc})',flush=True)
    if not chunks:
        raise RuntimeError(f'No models could be reconstructed. Failures: {failed}')
    geometry=pd.concat(chunks,ignore_index=True)
    if save_masks and masks_dir is not None:
        out=Path(masks_dir); out.mkdir(parents=True,exist_ok=True)
        with (out/'train_changed_identities.jsonl').open('w',encoding='utf-8') as f:
            for item in saved:
                f.write(json.dumps(item)+'\n')
    return geometry,failed


REACH=['train_unlabeled_reach']
SPEC=REACH+['literal_count','source_length','removed_count','nearest_distance']
MODEL=SPEC+['grid','min_leaf','actual_depth','used_variables','leaves','sdd_elements']
GROUPS={
    'reach':REACH,
    'reach+specificity':SPEC,
    'reach+model':MODEL,
    'reach+specificity+locality':MODEL+['locality_mean','locality_median'],
    'reach+specificity+boundary':MODEL+['boundary_mean'],
    'reach+specificity+density':MODEL+['density_nearest_mean','pattern_frequency_mean'],
    'reach+specificity+overlap':MODEL+['mean_overlap','candidate_diversity','identical_regions'],
    'all structural+geometry':MODEL+['locality_mean','locality_median','boundary_mean',
                     'density_nearest_mean','pattern_frequency_mean','changed_coherence',
                     'mean_overlap','candidate_diversity','identical_regions','n_nested_alternatives',
                     'n_alternatives'],
}


def merged_for_prediction(candidates,geom):
    out=candidates.merge(geom,on=KEY,how='inner',validate='one_to_one')
    if out.empty:
        raise ValueError('No matching geometry and revision rows')
    # A model's validation accuracy is not a label-free predictor; excluded.
    out['mistake_group']=out['model_id'].astype(str)+'::'+out['mistake_index'].astype(str)
    return out


def probability_model(X,y,weights=None):
    y=np.asarray(y,dtype=int)
    if len(np.unique(y))<2:
        # No outcome variation in the training fold: frozen constant prior.
        return float(y.mean())
    model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,add_indicator=True,keep_empty_features=True),
                        StandardScaler(),LogisticRegression(max_iter=1000,
                            class_weight='balanced',random_state=0))
    if weights is None:
        model.fit(X,y)
    else:
        model.fit(X,y,logisticregression__sample_weight=np.asarray(weights,dtype=float))
    return model


def predict_positive(model,X):
    if isinstance(model,float):
        return np.full(len(X),model,dtype=float)
    return model.predict_proba(X)[:,1]


def task_holdout(data, feature_groups=GROUPS):
    """Fit on other tasks' VALIDATION outcomes; score both val and test for held-out task.

    No test labels used for feature choice, fitting, or probability generation.
    Results require at least two distinct tasks.
    """
    if data['task'].nunique()<2:
        raise ValueError('Need >=2 tasks for task-held-out evaluation')
    if data['val_net_gain'].isna().any():
        raise ValueError('Validation outcome missing; cannot fit label-safe predictors')
    scores=[]
    for task in sorted(data['task'].unique()):
        train=data[data['task']!=task]
        held=data[data['task']==task]
        y=(train['val_net_gain']>0).astype(int).to_numpy()
        # Equal total weight per feedback mistake (regardless of number of tied candidates).
        n_by_mistake=train.groupby(GROUP)['candidate_index'].transform('size').to_numpy()
        train_weights=1/np.maximum(n_by_mistake,1)
        for name,fs in feature_groups.items():
            missing=set(fs)-set(data.columns)
            if missing:
                raise KeyError(f'Missing structural predictors: {sorted(missing)}')
            model=probability_model(train[fs],y,weights=train_weights)
            p=predict_positive(model,held[fs])
            for row,prob in zip(held.itertuples(index=False),p):
                scores.append(dict(model_id=row.model_id,mistake_index=row.mistake_index,
                    candidate_index=row.candidate_index,task=row.task,feature_set=name,
                    probability=float(prob)))
    preds=pd.DataFrame(scores)
    merged=preds.merge(data[KEY+['val_net_gain','test_net_gain','test_corrections','test_new_errors',
                    'enumeration_complete','mistake_group']],on=KEY,validate='many_to_one')
    return merged


def score_by_task(preds,label='val_net_gain'):
    out=[]
    for (method,task),p in preds.groupby(['feature_set','task']):
        p=p[p[label].notna()]
        y=(p[label]>0).astype(int)
        auc=float(roc_auc_score(y,p['probability'])) if y.nunique()==2 else np.nan
        out.append(dict(feature_set=method,task=task,n=len(p),positive=int(y.sum()),auc=auc))
    return pd.DataFrame(out)


def pooled_scores(preds,label='val_net_gain'):
    out=[]
    for name,p in preds.groupby('feature_set'):
        p=p[p[label].notna()]
        y=(p[label]>0).astype(int)
        auc=float(roc_auc_score(y,p['probability'])) if y.nunique()==2 else np.nan
        out.append(dict(feature_set=name,n=len(p),n_mistakes=p['mistake_group'].nunique(),
                        n_tasks=p['task'].nunique(),positive=int(y.sum()),positive_rate=float(y.mean()),
                        auc=auc,brier=float(brier_score_loss(y,p['probability']))))
    return pd.DataFrame(out).sort_values('auc',ascending=False)


def bootstrap_auc_difference(preds, base='reach', new='all structural+geometry',
                             label='test_net_gain', boots=300, seed=4):
    wide=preds[preds.feature_set.isin([base,new])].pivot(index=KEY,columns='feature_set',values='probability')
    y=preds[preds.feature_set==base].set_index(KEY)[[label,'mistake_group']]
    wide=wide.join(y).dropna(subset=[base,new,label])
    if len(wide)==0:
        raise ValueError('No paired predictions for bootstrap')
    actual=(wide[label].to_numpy()>0).astype(int)
    if len(np.unique(actual))<2:
        return dict(n=len(wide),n_groups=wide.index.get_level_values('model_id').nunique(),delta=np.nan,ci_low=np.nan,ci_high=np.nan)
    delta=float(roc_auc_score(actual,wide[new])-roc_auc_score(actual,wide[base]))
    rng=np.random.default_rng(seed)
    model_ids=wide.index.get_level_values('model_id').to_numpy()
    members={group:np.flatnonzero(model_ids==group) for group in np.unique(model_ids)}
    groups=np.array(list(members))
    estimates=[]
    for _ in range(boots):
        selected=rng.choice(groups,len(groups),replace=True)
        ix=np.concatenate([members[g] for g in selected])
        if len(np.unique(actual[ix]))<2:
            continue
        estimates.append(roc_auc_score(actual[ix],wide[new].to_numpy()[ix])-
                         roc_auc_score(actual[ix],wide[base].to_numpy()[ix]))
    return dict(n=len(wide),n_groups=len(groups),delta=delta,
                ci_low=float(np.quantile(estimates,.025)) if estimates else np.nan,
                ci_high=float(np.quantile(estimates,.975)) if estimates else np.nan)


def selection_comparison(preds, data, seed=3):
    """Choose candidates without test labels; retrospective oracle explicitly separate."""
    target=data.drop_duplicates(KEY).copy()
    wide=preds.pivot(index=KEY,columns='feature_set',values='probability').reset_index()
    target=target.merge(wide,on=KEY,validate='one_to_one')
    rng=np.random.default_rng(seed)
    results=[]
    for _,part in target.groupby(GROUP,sort=False):
        part=part.copy().sort_values('candidate_index')
        choices={
          'first discovered': part.iloc[0],
          'random':part.iloc[rng.integers(len(part))],
          'smallest reach':part.sort_values(['train_unlabeled_reach','candidate_index']).iloc[0],
          'largest reach':part.sort_values(['train_unlabeled_reach','candidate_index'],ascending=[False,True]).iloc[0],
          'predicted benefit':part.sort_values(['all structural+geometry','candidate_index'],ascending=[False,True]).iloc[0],
          'oracle best (test hindsight)':part.sort_values(['test_net_gain','candidate_index'],ascending=[False,True]).iloc[0],
        }
        for method,r in choices.items():
            if method=='predicted benefit' and r['all structural+geometry']<0.5:
                results.append(dict(method='predicted benefit or abstain',model_id=r['model_id'],
                    mistake_index=r['mistake_index'],task=r['task'],
                    candidate_index=np.nan,corrections=0,new_errors=0,net_gain=0,abstained=1))
            else:
                outmethod='predicted benefit or abstain' if method=='predicted benefit' else method
                results.append(dict(method=outmethod,model_id=r['model_id'],mistake_index=r['mistake_index'],
                    task=r['task'],candidate_index=r['candidate_index'],
                    corrections=r['test_corrections'],new_errors=r['test_new_errors'],
                    net_gain=r['test_net_gain'],abstained=0))
        # The oracle with abstention is a separate hindsight benchmark, never a deployable method.
        best=choices['oracle best (test hindsight)']
        results.append(dict(method='oracle or abstain (test hindsight)',model_id=best['model_id'],
                 mistake_index=best['mistake_index'],task=best['task'],
                 candidate_index=best.candidate_index if best.test_net_gain>0 else np.nan,
                 corrections=best.test_corrections if best.test_net_gain>0 else 0,
                 new_errors=best.test_new_errors if best.test_net_gain>0 else 0,
                 net_gain=max(0,best.test_net_gain),abstained=int(best.test_net_gain<=0)))
    return pd.DataFrame(results)


def selection_summary(choices):
    choices=choices.copy()
    choices['safe_positive']=((choices['corrections']>0)&(choices['new_errors']==0))
    return choices.groupby('method').agg(
       mistakes=('net_gain','size'),mean_gain=('net_gain','mean'),median_gain=('net_gain','median'),
       min_gain=('net_gain','min'),q1_gain=('net_gain',lambda s:s.quantile(.25)),
       q3_gain=('net_gain',lambda s:s.quantile(.75)),max_gain=('net_gain','max'),
       total_corrections=('corrections','sum'),total_new_errors=('new_errors','sum'),
       positive_rate=('net_gain',lambda s:float((s>0).mean())),
       safe_positive_rate=('safe_positive','mean'),
       abstained=('abstained','sum'),
    ).reset_index().sort_values('mean_gain',ascending=False)


def matched_locality_pairs(data, reach_tolerance=0.02, label='test_net_gain'):
    """One fixed label-free selected pair per mistake, matched on reach."""
    records=[]
    for (mid,mi),part in data.groupby(GROUP):
        p=part.sort_values('candidate_index').reset_index(drop=True)
        candidates=[]
        for i in range(len(p)):
            for j in range(i+1,len(p)):
                a,b=p.iloc[i],p.iloc[j]
                if (pd.notna(a.locality_mean) and pd.notna(b.locality_mean) and
                    abs(a.train_unlabeled_reach-b.train_unlabeled_reach)<=reach_tolerance and
                    abs(a.locality_mean-b.locality_mean)>1e-6):
                    candidates.append((abs(a.locality_mean-b.locality_mean),i,j))
        if not candidates:
            continue
        _,i,j=max(candidates)
        a,b=p.iloc[i],p.iloc[j]
        better=a if a.locality_mean<b.locality_mean else b
        worse=b if a.locality_mean<b.locality_mean else a
        records.append(dict(model_id=mid,mistake_index=mi,task=better.task,
           reach_gap=abs(a.train_unlabeled_reach-b.train_unlabeled_reach),
           locality_gap=abs(a.locality_mean-b.locality_mean),
           gain_local=better[label],gain_distant=worse[label],
           local_wins=int(better[label]>worse[label]),tie=int(better[label]==worse[label])))
    return pd.DataFrame(records)


def make_synthetic_smoke_fixture():
    """Smoke-test-only sklearn DIGITS upscaled 8->28, NOT MNIST, NOT prime implicants."""
    from scipy.ndimage import zoom
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from application_mnist.experiments.revision_generalization.runner import evaluate_revision
    digits=load_digits()
    images=np.clip(np.round(zoom(digits.images,(1,3.5,3.5),order=1)/16*255),0,255).astype(np.uint8)
    y=digits.target.astype(np.uint8)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=10)
    raw=dict(train_images=images[tr],train_labels=y[tr],test_images=images[te],test_labels=y[te])
    tasks=[BinaryTask('pair',positive_digit=a,negative_digit=b)
           for a,b in [(3,8),(1,7),(4,9)]]
    trees=[{'name':'shallow','max_depth':3,'min_samples_leaf':8},
           {'name':'deep','max_depth':6,'min_samples_leaf':3}]
    settings=dict(tasks=[vars(t) for t in tasks],grids=[7,14],thresholds=[.2],trees=trees,
                  train_limit=160,test_limit=50,val_fraction=.20,seed=10,
                  feedback_split='val',evaluation_splits=['train','val','test'])
    mr=[]; mis=[]; rr=[]
    for task in tasks:
      for grid in settings['grids']:
        data=prepare_dataset(raw,task=task,features=FeatureSpec(grid_size=grid,threshold=.2),
              train_limit=160,test_limit=50,val_fraction=.2,seed=10)
        for tree_idx,tc in enumerate(trees):
          mid=f'{task.name}_g{grid}_t0.2_{tc["name"]}_{tree_idx}_s10'
          tree=fit_tree(data,TreeSettings(max_depth=tc['max_depth'],min_samples_leaf=tc['min_samples_leaf'],seed=10))
          pred={s:tree.predict(data[s+'_features']).astype(np.uint8) for s in ['train','val','test']}
          mr.append(dict(model_id=mid,task=task.name,grid=grid,threshold=.2,tree=tc['name'],
              seed=10,requested_depth=tc['max_depth'],min_leaf=tc['min_samples_leaf'],
              actual_depth=tree.get_depth(),leaves=tree.get_n_leaves(),
              used_variables=len(set(tree.tree_.feature[tree.tree_.feature>=0])),
              sdd_elements=np.nan,n_mistakes=0,status='ok',
              **{s+'_accuracy':float((pred[s]==data[s+'_labels']).mean()) for s in ['train','val','test']}))
          paths=leaf_paths(tree)
          errors=np.flatnonzero(data['val_labels']!=pred['val'])[:8]
          mr[-1]['n_mistakes']=len(errors)
          for mi in errors:
            desire=int(data['val_labels'][mi]); omega=data['val_features'][mi]
            leaf_pis=paths[desire]  # IMPORTANT: leaf path cubes, NOT PIs (smoke test only)
            if not leaf_pis:
                continue
            dists=[sum(omega[i]!=v for i,v in term) for term in leaf_pis]
            best=min(dists)
            sources=[t for t,d in zip(leaf_pis,dists) if d==best]
            uniques={}
            for source in sources:
                rho=tuple((int(i),int(v)) for i,v in source if int(omega[i])==v)
                uniques.setdefault(rho,source)
            mis.append(dict(model_id=mid,mistake_index=int(mi),task=task.name,grid=grid,
                    threshold=.2,tree=tc['name'],seed=10,feedback_split='val',
                    source_index=int(data['val_source_indices'][mi]),true_label=desire,
                    predicted_label=1-desire,desired_label=desire,nearest_distance=best,
                    reason_count=len(sources),distinct_revisions=len(uniques),
                    enumeration_complete=False,status='synthetic_leaf_paths_not_PI'))
            for ci,(rho,source) in enumerate(uniques.items()):
                removed=tuple((i,v) for i,v in source if (i,v) not in rho)
                for split in ['train','val','test']:
                    result=evaluate_revision(data[split+'_features'],data[split+'_labels'],
                              pred[split],desire,rho,exclude_index=int(mi) if split=='val' else None)
                    rr.append(dict(model_id=mid,mistake_index=int(mi),candidate_index=ci,
                           task=task.name,grid=grid,threshold=.2,tree=tc['name'],seed=10,
                           feedback_split='val',true_label=desire,predicted_label=1-desire,
                           desired_label=desire,nearest_distance=best,enumeration_complete=False,
                           source_count=1,source_length=len(source),weakened_length=len(rho),
                           removed_count=len(removed),source_reason=json.dumps(source),
                           weakened_reason=json.dumps(rho),removed_literals=json.dumps(removed),
                           evaluation_split=split,**result))
    return pd.DataFrame(mr),pd.DataFrame(mis),pd.DataFrame(rr),settings,raw


def paired_selection_difference(choices, method_a='predicted benefit or abstain',
                                method_b='smallest reach', boots=300, seed=17):
    """Paired gain difference with model-cluster bootstrap (same mistakes, same models)."""
    a=choices[choices.method==method_a][GROUP+['net_gain']].rename(columns={'net_gain':'gain_a'})
    b=choices[choices.method==method_b][GROUP+['net_gain']].rename(columns={'net_gain':'gain_b'})
    matched=a.merge(b,on=GROUP,validate='one_to_one')
    if matched.empty:
        return dict(n=0,delta=np.nan,ci_low=np.nan,ci_high=np.nan)
    matched['difference']=matched.gain_a-matched.gain_b
    models=matched.model_id.unique()
    rng=np.random.default_rng(seed)
    estimates=[]
    for _ in range(boots):
        draw=rng.choice(models,len(models),replace=True)
        estimates.append(float(np.concatenate([
            matched.loc[matched.model_id==model,'difference'].to_numpy() for model in draw
        ]).mean()))
    return dict(n=len(matched),n_models=len(models),
                delta=float(matched.difference.mean()),
                ci_low=float(np.quantile(estimates,.025)),
                ci_high=float(np.quantile(estimates,.975)))
