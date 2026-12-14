"""Generate and validate the paper's single minimum weakenings, without labels.

Default backend is the existing SDD implementation. A bounded, explicit tree-path
reference enumerator is provided for small support and dependency-free checks.
Both operate on the full Boolean feature cube, including concept features.
"""
from itertools import combinations
import numpy as np
from application_mnist.decision_tree.boolean_formula import tree_to_dnf
from .selection import parse_term, satisfies


def class_paths(model, names, desired):
    return (tree_to_dnf(model, names, positive_class=desired).terms,
            tree_to_dnf(model, names, positive_class=1-desired).terms)


def distance(paths, x):
    return min((sum(bool(x[i]) != v for i,v in t) for t in paths), default=None)


def implicant(term, opposite_paths):
    # A conjunction entails the class iff it conflicts with every opposite leaf.
    assignment = dict(term)
    return all(any(i in assignment and assignment[i] != v for i,v in p)
               for p in opposite_paths)


def validate_candidate(candidate, x, desired_paths, opposite_paths):
    rho = parse_term(candidate['reason'])
    source = parse_term(candidate['source_reason'])
    removed = parse_term(candidate['removed_literals'])
    d = distance(desired_paths, x)
    if not satisfies(x[None,:], rho)[0]:
        raise ValueError('Weakened reason does not cover feedback')
    if d is None:
        if source or removed or rho != tuple((i,bool(v)) for i,v in enumerate(x)):
            raise ValueError('Invalid constant-classifier fallback')
        return
    if any(i >= len(x) for i,_ in source):
        raise ValueError('Source literal outside feature schema')
    if d == 0 or len(removed) != d or rho != tuple((i,v) for i,v in source if bool(x[i]) == v) or removed != tuple((i,v) for i,v in source if bool(x[i]) != v):
        raise ValueError('Not a minimum-disagreement weakening of its source')
    if not implicant(source, opposite_paths) or any(implicant(source[:j]+source[j+1:], opposite_paths) for j in range(len(source))):
        raise ValueError('Source is not a prime implicant of the desired class')


class CandidateGenerator:
    def __init__(self, model, names, *, backend='sdd', max_models=48, max_reasons=100,
                 max_queries_per_model=1000, max_sdd_elements=150000, reference_support=14):
        self.model, self.names, self.backend = model, tuple(names), backend
        self.max_models, self.max_reasons, self.max_queries = max_models,max_reasons,max_queries_per_model
        if min(max_models,max_reasons,max_queries_per_model,reference_support,max_sdd_elements) < 1:
            raise ValueError('Search limits must be positive')
        self.paths = {c: class_paths(model,names,c) for c in (0,1)}
        self.support = sorted({i for paths in self.paths[1] for t in paths for i,_ in t})
        if backend == 'sdd':
            from application_mnist.revision.robdd import ROBDD
            self.bdd = ROBDD(len(names),max_nodes=max_sdd_elements,active_indices=self.support)
            self.root = self.bdd.dnf(self.paths[1][0])
        elif backend == 'reference':
            if len(self.support) > reference_support:
                raise ValueError(f'Reference backend limited to {reference_support} used features')
        else:
            raise ValueError('Choose sdd or reference backend')

    def generate(self, x, desired):
        x = np.asarray(x)
        if x.shape != (len(self.names),) or not np.all(np.isin(x,(0,1))) or desired not in (0,1):
            raise ValueError('Invalid feedback')
        if self.model.predict(x[None,:])[0] == desired:
            raise ValueError('Feedback is already correctly classified')
        paths, opposite = self.paths[desired]
        d = distance(paths,x)
        if d is None:
            candidates = [dict(id=0,reason=tuple((i,bool(v)) for i,v in enumerate(x)),source_reason=(),removed_literals=(),fallback=True,source_count=0)]
            return candidates, dict(enumeration_complete=True,nearest_distance=None,nearest_models_seen=0,message='Paper constant-class fallback',source_count=0)
        if self.backend == 'sdd':
            from application_mnist.revision.reasons import min_disagreement_reasons
            found = min_disagreement_reasons(self.bdd,self.root,x,desired_label=desired,max_models=self.max_models,max_reasons=self.max_reasons,max_queries_per_model=self.max_queries)
            if found.nearest_distance != d:
                raise AssertionError('Tree/SDD minimum distance disagreement')
            reasons, complete, seen, message = found.reasons,found.complete,found.nearest_models_seen,found.message
        else:
            reasons, complete, seen, message = self._reference(x,paths,opposite,d)
        groups = {}
        for source in reasons:
            rho = tuple((i,v) for i,v in source if bool(x[i]) == v)
            groups.setdefault(rho,[]).append(source)
        candidates=[]
        for cid,(rho,sources) in enumerate(sorted(groups.items())):
            source=sources[0]
            c=dict(id=cid,reason=rho,source_reason=source,removed_literals=tuple(t for t in source if t not in rho),source_count=len(sources),fallback=False)
            validate_candidate(c,x,paths,opposite)
            candidates.append(c)
        return candidates,dict(enumeration_complete=bool(complete),nearest_distance=d,nearest_models_seen=seen,message=message,source_count=len(reasons))

    def _reference(self,x,paths,opposite,d):
        # Every closest desired leaf yields a closest model by copying x elsewhere.
        flips=sorted({tuple((i,v) for i,v in p if bool(x[i])!=v) for p in paths if sum(bool(x[i])!=v for i,v in p)==d})
        reasons=[]; complete=len(flips)<=self.max_models; seen=0
        for fixed in flips[:self.max_models]:
            seen+=1; local=[]; checks=0
            optional=[(i,bool(x[i])) for i in self.support if i not in dict(fixed)]
            for k in range(len(optional)+1):
                for subset in combinations(optional,k):
                    if any(set(t).issubset(subset) for t in local): continue
                    if checks>=self.max_queries:
                        complete=False; break
                    checks+=1
                    term=tuple(sorted(fixed+subset))
                    if implicant(term,opposite):
                        if len(reasons)>=self.max_reasons:
                            return reasons,False,seen,'Reference reason limit'
                        local.append(subset); reasons.append(term)
                if checks>=self.max_queries: complete=False; break
        return reasons,complete,seen,'Complete' if complete else 'Reference search truncated'
