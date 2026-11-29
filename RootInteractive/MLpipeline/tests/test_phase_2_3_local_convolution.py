"""Always-run contracts for the opt-in Phase 2.3 candidate, including oracles."""
import argparse
import importlib.util
from pathlib import Path
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
from scipy.special import ndtr


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

_here=Path(__file__).resolve().parent
_source=(_here/'MIForestErrPDF.py') if (_here/'MIForestErrPDF.py').exists() else _here.parent/'MIForestErrPDF.py'
mod=None


class LocalConvolutionContracts(unittest.TestCase):
    def test_combined_single_traversal_and_local_parity(self):
        m=self.model();q=self.Q
        expected=(m.predict(q),m.predictLinear(q,return_diagnostics=True),m.predictReducibleVariance(q),
            m.predictLocalConvolution(q,degrees=[1,1,1,0],sigma=[.2,.2,.2,0]))
        with ExitStack() as stack:
            calls=[stack.enter_context(patch.object(t,'apply',wraps=t.apply)) for block in m.block_trees_ for t in block]
            chunks=list(m._combined_prediction_chunks(q,linear=True,variance=True,members=True,
                chunk_rows=7,local_options=dict(degrees=[1,1,1,0],sigma=[.2,.2,.2,0])))
            self.assertTrue(all(c.call_count==3 for c in calls))
        np.testing.assert_array_equal(np.concatenate([v['mean'] for _,_,v in chunks]),expected[0])
        np.testing.assert_allclose(np.concatenate([v['variance'] for _,_,v in chunks]),expected[2],rtol=1e-12,atol=1e-14)
        for key in expected[1]:
            np.testing.assert_allclose(np.concatenate([v['linear'][key] for _,_,v in chunks]),expected[1][key],rtol=1e-10,atol=1e-12,equal_nan=True)
        for key in expected[3]:
            np.testing.assert_allclose(np.concatenate([v['local'][key] for _,_,v in chunks]),expected[3][key],rtol=1e-10,atol=1e-12,equal_nan=True)
        for first,last,value in chunks:
            np.testing.assert_allclose(value['members']['Mean'].mean(1),expected[0][first:last],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(value['members']['Linear'].mean(1),expected[1]['mean'][first:last],rtol=1e-10,atol=1e-12)

    def test_combined_two_iteration_seed_replay_and_requests(self):
        for layout in ('historical','fixed'):
            options=dict(block_sampling=layout,n_blocks=8,min_tree=8,mean_depth=12,niter_max=2,
                n_jobs=1,random_state=19,verbose=0,store_leaf_stats=True,smear_sigma=[.02,.02,.01,0])
            if layout=='historical':options.update(tree_fraction=.5/8,n_blocks=None)
            m=mod.MIForestErrPDF('Regressor',options).fit(self.X,self.X[:,0]+self.X[:,1])
            kw=dict(augment=True,random_state=51)
            expected=(m.predict(self.Q,**kw),m.predictLinear(self.Q,**kw),m.predictReducibleVariance(self.Q,**kw))
            chunks=list(m._combined_prediction_chunks(self.Q,linear=True,variance=True,chunk_rows=7,**kw))
            for key,value in zip(('mean','linear','variance'),expected):
                actual=np.concatenate([v[key]['mean'] if key=='linear' else v[key] for _,_,v in chunks])
                np.testing.assert_allclose(actual,value,rtol=1e-10,atol=1e-12)
            self.assertNotIn('members',chunks[0][2]);self.assertNotIn('local',chunks[0][2])
        with self.assertRaises(ValueError):
            list(m._combined_prediction_chunks(self.Q,augment=True,local_options={}))
    @classmethod
    def setUpClass(cls):
        global mod
        if mod is None:mod=load(_source,'phase23_candidate')
        cls.X=np.random.default_rng(731).uniform(-1,1,(1200,4)).astype('float32')
        cls.Q=np.random.default_rng(943).uniform(-1.3,1.3,(21,4)).astype('float32')

    def model(self, degrees=False, **tree_options):
        y=self.X[:,0].astype(float)+2*self.X[:,1]+3*self.X[:,2]
        if degrees:y=self.X[:,0].astype(float)**2+2*self.X[:,1]
        options=dict(block_sampling='historical',tree_fraction=.5/8,niter_max=1,
            n_jobs=1,random_state=17,verbose=0,store_leaf_stats=True,
            smear_sigma=[.2,.2,.2,0])
        return mod.MIForestErrPDF('Regressor',options,**tree_options).fit(self.X,y)

    def test_gaussian_mass_analytic_tails_and_zero_width(self):
        mass=mod._ri_gaussian_leaf_mass(np.array([[0.],[0.],[0.]]),
            np.array([[-np.inf],[0.],[8.]]),np.array([[0.],[np.inf],[9.]]),np.array([1.]))
        np.testing.assert_allclose(mass[:2],[.5,.5],atol=0,rtol=0)
        self.assertGreater(mass[2],0)
        np.testing.assert_allclose(mass[2],ndtr(-8)-ndtr(-9),rtol=1e-14)
        z=mod._ri_gaussian_leaf_mass(np.array([[0.],[0.]]),
            np.array([[-np.inf],[0.]]),np.array([[0.],[np.inf]]),np.array([0.]))
        np.testing.assert_array_equal(z,[1.,0.])

    def test_parent_zero_and_zero_sigma_preserve_unsmeared_tree_mean(self):
        m=self.model();expected=m.predict(self.Q)
        for levels,sigma in [(0,[.2,.2,.2,0]),(1,[0,0,0,0])]:
            out=m.predictLocalConvolution(self.Q,degrees=[1,1,1,0],sigma=sigma,parent_levels=levels)
            np.testing.assert_allclose(out['mean_parent_convolved'],expected,rtol=1e-14,atol=1e-14)
            np.testing.assert_allclose(out['parent_variance_raw'],m.predictReducibleVariance(self.Q),rtol=1e-13,atol=1e-14)

    def test_affine_recovery_active_coordinates_and_independent_halves(self):
        m=self.model();o=m.predictLocalConvolution(self.Q,degrees=[1,1,1,0],parent_levels=1)
        self.assertFalse(o['fallback'].any())
        expected=self.Q[:,0].astype(float)+2*self.Q[:,1]+3*self.Q[:,2]
        np.testing.assert_allclose(o['mean_local'],expected,atol=2e-6,rtol=1e-6)
        np.testing.assert_allclose(o['gradient'],np.tile([1,2,3,0],(len(self.Q),1)),atol=3e-6,rtol=1e-6)
        np.testing.assert_array_equal(o['mean_local'],o['mean_local_convolved'])
        # Half outputs use separate normal equations, not copied full-fit means.
        noisy=m.predictLocalConvolution(self.Q,degrees=[1,1,1,0],ridge=.1)
        self.assertGreater(np.max(abs(noisy['local_half_A']-noisy['local_half_B'])),1e-7)

    def test_quadratic_degree_and_analytic_polynomial_convolution(self):
        m=self.model(degrees=True)
        o=m.predictLocalConvolution(self.Q,degrees=[2,1,0,0],parent_levels=1)
        self.assertFalse(o['fallback'].any())
        expected=self.Q[:,0].astype(float)**2+2*self.Q[:,1]
        np.testing.assert_allclose(o['mean_local'],expected,atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(o['mean_local_convolved']-o['mean_local'],.2**2,atol=1e-10)
        np.testing.assert_allclose(o['curvature'][:,0],2.,atol=1e-9)

    def test_chunk_work_budget_determinism_and_baseline_unchanged(self):
        m=self.model();before=m.predict(self.Q).copy();linear=m.predictLinear(self.Q).copy()
        a=m.predictLocalConvolution(self.Q,degrees=[1,1,1,0],chunk_rows=21,max_working_mb=2)
        b=m.predictLocalConvolution(self.Q,degrees=[1,1,1,0],chunk_rows=3,max_working_mb=.001)
        for key in a:np.testing.assert_allclose(a[key],b[key],rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=key)
        np.testing.assert_array_equal(before,m.predict(self.Q))
        np.testing.assert_array_equal(linear,m.predictLinear(self.Q))

    def test_full_root_convolution_against_independent_recursive_oracle(self):
        m=self.model();q=self.Q[:3];sigma=np.array([.2,.2,.2,0])
        o=m.predictLocalConvolution(q,degrees=[0,0,0,0],parent_levels=100000)
        results=[]
        for block in m.block_trees_:
            tree=block[0].tree_
            def visit(node,x,lo,hi):
                left,right=tree.children_left[node],tree.children_right[node]
                if left==-1:
                    factors=[]
                    for j,s in enumerate(sigma):
                        if s==0:factors.append(float(lo[j]<x[j]<=hi[j]))
                        else:
                            aa=(lo[j]-x[j])/s;bb=(hi[j]-x[j])/s
                            factors.append(ndtr(-aa)-ndtr(-bb) if aa>=0 else ndtr(bb)-ndtr(aa))
                    return np.prod(factors)*tree.value[node,0,0]
                j=tree.feature[node];cut=tree.threshold[node]
                high=hi.copy();high[j]=min(high[j],cut)
                low=lo.copy();low[j]=max(low[j],cut)
                return visit(left,x,lo,high)+visit(right,x,low,hi)
            results.append([visit(0,x,np.full(4,-np.inf),np.full(4,np.inf)) for x in q])
        np.testing.assert_allclose(o['mean_parent_convolved'],np.mean(results,axis=0),atol=1e-13)
        np.testing.assert_allclose(o['retained_mass'],1.,atol=1e-14)
        np.testing.assert_allclose(o['mean_local'],o['mean_parent_convolved'],atol=1e-13)

    def test_noisy_weighted_fit_against_independent_lstsq(self):
        m=self.model().fit(self.X,self.X[:,0]+np.random.default_rng(41).normal(size=len(self.X)))
        q=self.Q[:2];sigma=np.array([.2,.2,.2,0])
        actual=m.predictLocalConvolution(q,sigma=sigma,degrees=[1,1,1,0],parent_levels=1)
        for row,x in enumerate(q):
            designs=[];targets=[];weights=[];means=[]
            for block in m.block_trees_:
                fitted=block[0];tree=fitted.tree_;size=tree.node_count
                parent=np.zeros(size,dtype=int);lo=np.full((size,4),-np.inf);hi=-lo.copy()
                for node in range(size):
                    left,right=tree.children_left[node],tree.children_right[node]
                    if left==-1:continue
                    parent[left]=parent[right]=node
                    lo[left]=lo[right]=lo[node];hi[left]=hi[right]=hi[node]
                    j=tree.feature[node];hi[left,j]=tree.threshold[node];lo[right,j]=tree.threshold[node]
                ancestor=parent[fitted.apply(x[None,:])[0]]
                ids=[];mass=[]
                for leaf in np.flatnonzero(tree.children_left==-1):
                    cur=leaf
                    while cur!=ancestor and cur!=0:cur=parent[cur]
                    if cur!=ancestor:continue
                    factors=[]
                    for j,width in enumerate(sigma):
                        if width==0:factors.append(float(lo[leaf,j]<x[j]<=hi[leaf,j]))
                        else:
                            a=(lo[leaf,j]-x[j])/width;b=(hi[leaf,j]-x[j])/width
                            factors.append(ndtr(-a)-ndtr(-b) if a>=0 else ndtr(b)-ndtr(a))
                    ids.append(leaf);mass.append(np.prod(factors))
                weight=np.array(mass)/sum(mass);y=tree.value[ids,0,0]
                delta=fitted._ri_leaf_stats['centroid'][ids,:3]-x[:3]
                designs.append(np.column_stack([np.ones(len(ids)),delta]))
                targets.append(y);weights.append(weight);means.append(weight@y)
            X=np.vstack(designs);y=np.concatenate(targets);w=np.sqrt(np.concatenate(weights))
            beta=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
            np.testing.assert_allclose(actual['mean_parent_convolved'][row],np.mean(means),atol=1e-12)
            np.testing.assert_allclose(actual['mean_local'][row],beta[0],atol=1e-10)
            np.testing.assert_allclose(actual['gradient'][row,:3],beta[1:],atol=1e-9)

    def test_fixed_and_historical_multi_iteration_variance_contract(self):
        for layout in ('fixed','historical'):
            options=dict(block_sampling=layout,n_blocks=8,min_tree=8,mean_depth=12,
                niter_max=2,n_jobs=1,random_state=19,verbose=0,store_leaf_stats=True)
            if layout=='historical':options.update(tree_fraction=.5/8,n_blocks=None)
            m=mod.MIForestErrPDF('Regressor',options).fit(self.X,self.X[:,0]+self.X[:,1])
            result=m.predictLocalConvolution(self.Q,sigma=[0,0,0,0],degrees=[1,1,1,0])
            np.testing.assert_allclose(result['parent_variance_raw'],m.predictReducibleVariance(self.Q),atol=1e-14,rtol=1e-12)

    def test_ridge_condition_and_coefficients_against_augmented_lstsq(self):
        # Root support makes every terminal region independently enumerable.
        # SVD of an augmented design supplies a solver/condition oracle distinct
        # from production normal-equation eigendecomposition and solve.
        m=self.model();q=self.Q[:3];sigma=np.array([.6,.6,.6,.6])
        for ridge in (0., .2, 2.):
            actual=m.predictLocalConvolution(q,sigma=sigma,degrees=[1,1,1,0],
                parent_levels=100000,ridge=ridge)
            for row,x in enumerate(q):
                designs=[];targets=[];weights=[];sides=[]
                for b,block in enumerate(m.block_trees_):
                    tree=block[0];stat=tree._ri_leaf_stats;ids=stat['leaf']
                    lo=(stat['cell_lower'][ids]-x)/sigma
                    hi=(stat['cell_upper'][ids]-x)/sigma
                    factors=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
                    mass=factors.prod(axis=1);weight=mass/mass.sum()
                    delta=stat['centroid'][ids,:3]-x[:3]
                    designs.append(np.column_stack([np.ones(len(ids)),delta]))
                    targets.append(tree.tree_.value[ids,0,0]);weights.append(weight)
                    sides.append(np.full(len(ids),b%2))
                X=np.vstack(designs);y=np.concatenate(targets)
                w=np.concatenate(weights);side=np.concatenate(sides)
                for label,select,trees in [('full',np.ones(len(y),dtype=bool),len(m.block_trees_)),
                    ('A',side==0,len(m.block_trees_)//2),('B',side==1,len(m.block_trees_)//2)]:
                    design=X[select];weight=w[select]/trees
                    scales=np.sqrt(np.sum(weight[:,None]*design**2,axis=0))
                    weighted=(design/scales)*np.sqrt(weight[:,None])
                    penalty=np.diag([0.,np.sqrt(ridge),np.sqrt(ridge),np.sqrt(ridge)])
                    augmented=np.vstack([weighted,penalty])
                    target=np.r_[y[select]*np.sqrt(weight),np.zeros(4)]
                    beta=np.linalg.lstsq(augmented,target,rcond=None)[0]/scales
                    singular=np.linalg.svd(augmented,compute_uv=False)
                    condition=(singular[0]/singular[-1])**2
                    cond_key='condition' if label=='full' else 'local_half_'+label+'_condition'
                    mean_key='mean_local' if label=='full' else 'local_half_'+label
                    np.testing.assert_allclose(actual[cond_key][row],condition,rtol=1e-11,atol=1e-12)
                    np.testing.assert_allclose(actual[mean_key][row],beta[0],rtol=1e-10,atol=1e-12)
                    if label=='full':np.testing.assert_allclose(actual['gradient'][row,:3],beta[1:],rtol=1e-10,atol=1e-12)

    def test_one_singular_half_is_reported_without_hiding_full_fit(self):
        m=self.model()
        # Controlled geometry-statistic fixture: half A has no identifiable A
        # slope; half B and the full fit retain independent varying centroids.
        for b,block in enumerate(m.block_trees_):
            if b%2==0:
                for tree in block:tree._ri_leaf_stats['centroid'][:,0]=0.
        q=self.Q[:5]
        actual=m.predictLocalConvolution(q,sigma=[.6]*4,degrees=[1,1,1,0],parent_levels=100000)
        self.assertTrue(actual['local_half_A_fallback'].all())
        self.assertTrue((actual['local_half_A_condition']>1e12).all())
        self.assertFalse(actual['local_half_B_fallback'].any())
        self.assertFalse(actual['fallback'].any())
        np.testing.assert_array_equal(actual['local_half_A'],actual['parent_half_A'])
        self.assertEqual(actual['local_half_A_fallback'].dtype,np.dtype(bool))

    def test_empty_half_diagnostics_are_shaped(self):
        out=self.model().predictLocalConvolution(self.Q[:0],degrees=[1,1,1,0])
        for label in ('A','B'):
            self.assertEqual(out['local_half_'+label+'_fallback'].shape,(0,))
            self.assertEqual(out['local_half_'+label+'_condition'].shape,(0,))
            self.assertEqual(out['local_half_'+label+'_fallback'].dtype,np.dtype(bool))

    def test_condition_gate_uses_unpenalized_intercept_at_large_ridge(self):
        m=self.model()
        for block in m.block_trees_:
            for tree in block:tree._ri_leaf_stats['centroid'][:,0]=0.
        q=self.Q[:1].copy();q[:,0]=1.
        # Scaled design [1,-1]: actual matrix [[1,-1],[-1,1+ridge]].
        # The old (eigen+ridge) ratio approaches 1 and wrongly admits both.
        for ridge,expected_fallback in ((1e11,False),(2e12,True)):
            out=m.predictLocalConvolution(q,sigma=[.6]*4,degrees=[1,0,0,0],
                parent_levels=100000,ridge=ridge)
            matrix=np.array([[1.,-1.],[-1.,1.+ridge]])
            expected=np.linalg.cond(matrix)
            np.testing.assert_allclose(out['condition'],expected,rtol=1e-12)
            self.assertEqual(bool(out['fallback'][0]),expected_fallback)
            for label in ('A','B'):
                self.assertEqual(bool(out['local_half_'+label+'_fallback'][0]),expected_fallback)
            if expected_fallback:
                np.testing.assert_array_equal(out['mean_local'],out['mean_parent_convolved'])

    def test_batched_cdf_matches_coordinate_reference_exactly(self):
        rng=np.random.default_rng(519)
        q=rng.normal(size=(1001,4));lo=q+rng.normal(size=q.shape)
        hi=lo+rng.uniform(0,2,size=q.shape)
        lo[::11]=-np.inf;hi[::13]=np.inf
        for sigma in (np.array([.02,.02,.01,0]),np.ones(4),np.zeros(4)):
            expected=np.ones(len(q))
            for j,width in enumerate(sigma):
                if width==0:expected*=(q[:,j]>lo[:,j])&(q[:,j]<=hi[:,j])
                else:
                    a=(lo[:,j]-q[:,j])/width;b=(hi[:,j]-q[:,j])/width
                    expected*=np.maximum(0.,np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a)))
            np.testing.assert_array_equal(mod._ri_gaussian_leaf_mass(q,lo,hi,sigma),expected)

    def test_ragged_pair_order_and_work_bound(self):
        for counts in (np.array([0,1,9,0,2,33]),np.zeros(5,dtype=int),np.array([101])):
            starts=np.arange(len(counts))*1000
            cumulative=np.r_[0,np.cumsum(counts)]
            qi=np.searchsorted(cumulative[1:],np.arange(cumulative[-1]),side='right')
            li=starts[qi]+np.arange(cumulative[-1])-cumulative[qi]
            for limit in (1,7,10000):
                chunks=list(mod._ri_descendant_chunks(starts,counts,limit))
                self.assertTrue(all(len(a)<=limit for a,b in chunks))
                actual_q=np.concatenate([a for a,b in chunks]) if chunks else np.array([],dtype=int)
                actual_l=np.concatenate([b for a,b in chunks]) if chunks else np.array([],dtype=int)
                np.testing.assert_array_equal(actual_q,qi);np.testing.assert_array_equal(actual_l,li)

    def test_geometry_cache_reuse_level_replacement_and_refit(self):
        m=self.model();tree=m.block_trees_[0][0]
        first=mod._ri_parent_geometry(tree,1)
        self.assertIs(first,mod._ri_parent_geometry(tree,1))
        changed=mod._ri_parent_geometry(tree,0)
        self.assertIsNot(first,changed)
        self.assertIs(changed,mod._ri_parent_geometry(tree,0))
        np.testing.assert_array_equal(changed['ancestor'],np.arange(tree.tree_.node_count))
        leaf=tree._ri_leaf_stats['leaf']
        np.testing.assert_array_equal(np.sort(changed['value']),np.sort(tree.tree_.value[leaf,0,0]))
        m.fit(self.X,self.X[:,0])
        replacement=m.block_trees_[0][0]
        self.assertIsNot(tree,replacement)
        self.assertIsNot(first,mod._ri_parent_geometry(replacement,1))

    def test_thread_reduction_order_and_single_job_dispatch(self):
        m=self.model();q=self.Q
        one=m.predictLocalConvolution(q,degrees=[1,1,1,0],max_working_mb=2.)
        for jobs in (2,4):
            m.optionsErrPDF['n_jobs']=jobs
            actual=m.predictLocalConvolution(q,degrees=[1,1,1,0],max_working_mb=2.)
            for key in one:np.testing.assert_array_equal(one[key],actual[key],err_msg=key)
        m.optionsErrPDF['n_jobs']=1
        # Fitting is outside this patch. Prediction must not instantiate joblib
        # Parallel at jobs=1, including augmented streams and statistics.
        with patch.object(mod,'Parallel',side_effect=AssertionError('serial dispatch')):
            m.predict(q);m.predictLinear(q);m.predictReducibleVariance(q)
            m.predict(q,augment=True,random_state=4)
            m.predictStat(q,{'mean':True,'quantile':[.1,.5,.9]},treeType='all')

    def test_singular_design_falls_back_without_inventing_gradient(self):
        X=self.X.copy();X[:,3]=0
        m=self.model().fit(X,X[:,0]+2*X[:,1])
        Q=self.Q.copy();Q[:,3]=0
        o=m.predictLocalConvolution(Q,degrees=[1,1,1,1])
        self.assertTrue(o['fallback'].all())
        self.assertTrue(np.isnan(o['gradient']).all())
        np.testing.assert_array_equal(o['mean_local'],o['mean_parent_convolved'])

    def test_invalid_options_growth_empty_and_fallback(self):
        m=self.model()
        for kw in [dict(degrees=[True,1,1,0]),dict(degrees=[1,1]),dict(degrees=[3,1,1,0]),
                   dict(parent_levels=-1),dict(parent_levels=True),dict(chunk_rows=0),
                   dict(sigma=[-1,0,0,0]),dict(max_working_mb=0),dict(ridge=-1)]:
            with self.assertRaises(ValueError):m.predictLocalConvolution(self.Q,**kw)
        with self.assertRaisesRegex(ValueError,'unrestricted'):
            self.model(min_samples_leaf=2).predictLocalConvolution(self.Q)
        out=m.predictLocalConvolution(self.Q[:0],degrees=[1,1,1,0])
        self.assertEqual(out['gradient'].shape,(0,4))
        degenerate=m.predictLocalConvolution(self.Q,degrees=[1,1,1,1],sigma=[0,0,0,0],parent_levels=0)
        # D is retained only if requested; no hardwired removal in model API.
        self.assertEqual(degenerate['gradient'].shape,(len(self.Q),4))

    def _public_model(self, layout='fixed', repeats=1, chunk=7, y=None, **options):
        settings=dict(block_sampling=layout,n_blocks=16,niter_max=repeats,
            n_jobs=1,random_state=37,store_leaf_stats=True,fit_noise=False,
            prediction_chunk_rows=chunk,verbose=0)
        settings.update(options)
        if y is None:
            y=self.X[:,0].astype(float)+2*self.X[:,1]+3*self.X[:,2]+np.random.default_rng(43).normal(size=len(self.X))
        return mod.MIForestErrPDF('Regressor',settings,min_samples_leaf=1).fit(self.X,y)

    def _public_oracle(self, model, queries, ridge=0.):
        # Independent direct tree inspection and augmented least squares; no
        # production selection, regression, corrected-member or statistic helper.
        B=len(model.block_trees_);L=len(model.block_trees_[0]);d=queries.shape[1]
        raw=[];centroids=[]
        for block in model.block_trees_:
            for tree in block:
                ids=tree.apply(queries)
                raw.append(tree.tree_.value[ids,0,0])
                centroids.append(tree._ri_leaf_stats['centroid'][ids])
        raw=np.asarray(raw).T
        delta=np.stack(centroids,axis=1)-queries[:,None,:]
        means=[];gradients=[];corrected=[]
        for q,z,y in zip(queries,delta,raw):
            scale=np.std(z,axis=0)
            design=np.column_stack([np.ones(len(z)),z/scale])
            if ridge:
                penalty=np.zeros((d,d+1));penalty[:,1:]=np.sqrt(len(z)*ridge)*np.eye(d)
                design=np.vstack([design,penalty]);yfit=np.r_[y,np.zeros(d)]
            else:yfit=y
            coefficients=np.linalg.lstsq(design,yfit,rcond=None)[0]
            g=coefficients[1:]/scale
            means.append(coefficients[0]);gradients.append(g)
            corrected.append((y-z@g).reshape(B,L).mean(axis=1))
        return np.asarray(means),np.asarray(gradients),np.asarray(corrected)

    def test_public_linear_independent_statistics_and_ridge(self):
        request={'mean':True,'std':True,'median':True,'quantile':[.9,.1,.5,.3,.7,.1], 'trim_mean':[0.,.2]}
        import copy
        from scipy.stats import trim_mean
        saved=copy.deepcopy(request)
        for layout in ('fixed','historical'):
            for repeats in (1,2):
                m=self._public_model(layout,repeats)
                for ridge in (0.,.03):
                    mean,gradient,u=self._public_oracle(m,self.Q,ridge)
                    out=m.predictStat(self.Q,request,treeType='all',prediction='linear',ridge=ridge,return_diagnostics=True)
                    np.testing.assert_allclose(out['mean'],mean,rtol=1e-10,atol=1e-11)
                    np.testing.assert_allclose(out['diagnostics']['gradient'],gradient,rtol=1e-10,atol=1e-11)
                    np.testing.assert_allclose(out['std'],u.std(axis=1),rtol=1e-10,atol=1e-11)
                    np.testing.assert_allclose(out['median'],np.median(u,axis=1),rtol=1e-10,atol=1e-11)
                    for p in set(request['quantile']):
                        np.testing.assert_allclose(out['quantiles'][p],np.quantile(u,p,axis=1,method='linear'),rtol=1e-10,atol=1e-11)
                    for p in request['trim_mean']:
                        np.testing.assert_allclose(out['trim_mean'][p],trim_mean(u,p,axis=1),rtol=1e-10,atol=1e-11)
        self.assertEqual(request,saved)

    def test_public_linear_affine_width_and_gradients(self):
        y=self.X.astype(float)@np.array([1.,2.,3.,0.])+7.
        m=self._public_model(y=y)
        out=m.predictStat(self.Q,{'mean':True,'std':True,'median':True,'quantile':[0.,.1,.5,.9,1.]},treeType='all',prediction='linear',return_diagnostics=True)
        truth=self.Q.astype(float)@np.array([1.,2.,3.,0.])+7.
        self.assertFalse(out['diagnostics']['fallback'].any())
        np.testing.assert_allclose(out['mean'],truth,rtol=0,atol=2e-12)
        np.testing.assert_allclose(out['median'],truth,rtol=0,atol=2e-12)
        np.testing.assert_allclose(out['std'],0.,rtol=0,atol=2e-12)
        np.testing.assert_allclose(out['diagnostics']['gradient'],np.tile([1.,2.,3.,0.],(len(self.Q),1)),rtol=0,atol=3e-12)

    def test_public_linear_condition_forwarding_and_fallback(self):
        m=self._public_model()
        for limit in (1.,1e10):
            ref=m.predictLinear(self.Q,condition_limit=limit,return_diagnostics=True)
            out=m.predictStat(self.Q,{'mean':True,'std':True,'median':True,'quantile':[.1,.9]},treeType='all',prediction='linear',condition_limit=limit,return_diagnostics=True)
            np.testing.assert_array_equal(out['mean'],ref['mean'])
            for key in ('gradient','fallback','condition'):
                np.testing.assert_allclose(out['diagnostics'][key],ref[key],rtol=1e-13,atol=1e-13,equal_nan=True)
            if limit==1.:
                self.assertTrue(ref['fallback'].all())
                raw=m.predictStat(self.Q,{'std':True,'median':True,'quantile':[.1,.9]},treeType='all')
                for key in ('std','median'):np.testing.assert_array_equal(out[key],raw[key])
                for p in (.1,.9):np.testing.assert_array_equal(out['quantiles'][p],raw['quantiles'][p])

    def test_public_linear_collinear_fallback(self):
        X=self.X.copy();X[:,3]=X[:,0]
        Q=self.Q.copy();Q[:,3]=Q[:,0]
        options=dict(n_blocks=16,niter_max=1,n_jobs=1,store_leaf_stats=True,random_state=17,verbose=0)
        m=mod.MIForestErrPDF('Regressor',options).fit(X,X[:,0]+X[:,1])
        out=m.predictStat(Q,{'mean':True,'std':True},treeType='all',prediction='linear',return_diagnostics=True)
        self.assertTrue(out['diagnostics']['fallback'].all())
        self.assertTrue(np.isnan(out['diagnostics']['gradient']).all())
        raw=m.predictStat(Q,{'mean':True,'std':True},treeType='all')
        np.testing.assert_allclose(out['mean'],raw['mean'],rtol=0,atol=2e-15)
        np.testing.assert_array_equal(out['std'],raw['std'])

    def test_public_linear_empty_requests_batches_and_positions(self):
        import pandas as pd
        m=self._public_model()
        request={'mean':True,'std':True,'median':True,'quantile':[.1,.5,.9]}
        q=pd.DataFrame(self.Q,index=[4]*len(self.Q))
        out=m.predictStat(q,request,treeType='all',prediction='linear',return_diagnostics=True)
        for chunk in (1,5,100):
            m.optionsErrPDF['prediction_chunk_rows']=chunk
            other=m.predictStat(self.Q,request,treeType='all',prediction='linear',return_diagnostics=True)
            for name in ('mean','std','median'):np.testing.assert_allclose(out[name],other[name],rtol=1e-12,atol=1e-13)
        empty=m.predictStat(self.Q[:0],request,treeType='all',prediction='linear',return_diagnostics=True)
        self.assertEqual(empty['diagnostics']['gradient'].shape,(0,4))
        for name in ('mean','std','median'):self.assertEqual(empty[name].shape,(0,))
        with patch.object(m,'_linear_selections',side_effect=AssertionError('no work requested')):
            self.assertEqual(m.predictStat(self.Q,{},treeType='all',prediction='linear'),{})
        only=m.predictStat(self.Q,{'median':True},treeType='all',prediction='linear')
        self.assertEqual(set(only),{'median'})
        diagnostics=m.predictStat(self.Q,{},treeType='all',prediction='linear',return_diagnostics=True)
        self.assertEqual(set(diagnostics),{'diagnostics'})

    def test_public_linear_named_columns_and_request_shapes(self):
        import pandas as pd
        names=list('ABCD')
        X=pd.DataFrame(self.X,columns=names)
        Q=pd.DataFrame(self.Q,columns=names,index=[8]*len(self.Q))
        m=mod.MIForestErrPDF('Regressor',dict(n_blocks=16,niter_max=1,n_jobs=1,
            random_state=11,store_leaf_stats=True,verbose=0)).fit(X,self.X[:,0]+self.X[:,1])
        out=m.predictStat(Q,treeType='all',prediction='linear')
        self.assertEqual(set(out),{'mean','std'})
        np.testing.assert_array_equal(out['mean'],m.predictLinear(Q))
        with self.assertRaisesRegex(ValueError,'feature'):
            m.predictStat(Q[names[::-1]],treeType='all',prediction='linear')
        out=m.predictStat(Q,{'quantile':[]},treeType='all',prediction='linear')
        self.assertEqual(out,{'quantiles':{}})
        scalar=m.predictStat(Q,{'quantile':.5},treeType='all',prediction='linear')
        self.assertEqual(set(scalar['quantiles']),{.5})

    def test_public_linear_validation_and_single_traversal(self):
        m=self._public_model()
        for selector in (-1,0,1,True,None):
            with self.assertRaisesRegex(ValueError,'treeType'):
                m.predictStat(self.Q,treeType=selector,prediction='linear')
        for kw in (dict(ridge=-1),dict(ridge=True),dict(condition_limit=.9),dict(condition_limit=np.inf),dict(return_diagnostics=1)):
            with self.assertRaises(ValueError):m.predictStat(self.Q,treeType='all',prediction='linear',**kw)
        for request in ({'std2':True},{'quantile':True},{'quantile':[.1,False]},{'quantile':[-.1]},{'error':True}):
            with self.assertRaises(ValueError):m.predictStat(self.Q,request,treeType='all',prediction='linear')
        with self.assertRaises(ValueError):m.predictStat(self.Q,prediction='unknown')
        with self.assertRaises(TypeError):m.predictStat(self.Q,0,{},prediction='linear')
        no_stats=self._public_model(store_leaf_stats=False)
        with self.assertRaisesRegex(RuntimeError,'store_leaf_stats'):no_stats.predictStat(self.Q,treeType='all',prediction='linear')
        with ExitStack() as stack:
            calls=[stack.enter_context(patch.object(t,'apply',wraps=t.apply)) for t in m.estimators_]
            m.predictStat(self.Q,{'mean':True,'std':True,'median':True,'quantile':[.1,.5,.9]},treeType='all',prediction='linear')
            self.assertTrue(all(c.call_count==3 for c in calls))

    def test_public_linear_median_ties_and_quantile_batching(self):
        m=self._public_model(y=np.full(len(self.X),3.))
        with patch.object(np,'quantile',wraps=np.quantile) as calls:
            out=m.predictStat(self.Q,{'median':True,'quantile':[.1,.3,.5,.7,.9]},treeType='all',prediction='linear',condition_limit=1.)
        self.assertEqual(calls.call_count,3)
        np.testing.assert_array_equal(out['median'],np.full(len(self.Q),3.))
        for v in out['quantiles'].values():np.testing.assert_array_equal(v,out['median'])


    def test_public_mean_only_reuses_fit_batches(self):
        m=self._public_model(chunk=10000)
        expected=m.predictLinear(self.Q,return_diagnostics=True)
        with patch.object(m,'_combined_prediction_chunks',side_effect=AssertionError('member engine for mean-only request')):
            actual=m.predictStat(self.Q,{'mean':True},treeType='all',prediction='linear',return_diagnostics=True)
        np.testing.assert_array_equal(actual['mean'],expected['mean'])
        for key in ('gradient','fallback','condition'):
            np.testing.assert_array_equal(actual['diagnostics'][key],expected[key])

    def test_corrected_members_do_not_stack_offsets(self):
        m=self._public_model(repeats=2)
        expected=[]
        with patch.object(np,'stack',side_effect=AssertionError('full offset tensor')):
            for first,last,batch in m._combined_prediction_chunks(self.Q,linear=True,members=True,chunk_rows=7):
                q=self.Q[first:last]
                g=np.where(batch['linear']['fallback'][:,None],0.,batch['linear']['gradient'])
                oracle=[]
                for block in m.block_trees_:
                    for tree in block:
                        ids=tree.apply(q)
                        delta=tree._ri_leaf_stats['centroid'][ids]-q
                        oracle.append(tree.tree_.value[ids,0,0]-np.sum(delta*g,axis=1))
                np.testing.assert_allclose(batch['members']['Linear'],np.asarray(oracle).T,rtol=1e-12,atol=1e-13)
                expected.append((first,last))
        self.assertEqual(expected,[(0,7),(7,14),(14,21)])

    def test_solver_failure_isolated_to_affected_query(self):
        m=self._public_model(chunk=10000)
        expected=m.predictLinear(self.Q,return_diagnostics=True)
        solve=np.linalg.solve
        calls=[0]
        def intermittent(system,rhs):
            calls[0]+=1
            if system.ndim==3 or calls[0]==2:
                raise np.linalg.LinAlgError('singular fixture')
            return solve(system,rhs)
        with patch.object(np.linalg,'solve',side_effect=intermittent):
            actual=m.predictStat(self.Q,{'mean':True,'std':True},treeType='all',prediction='linear',return_diagnostics=True)
        self.assertTrue(actual['diagnostics']['fallback'][0])
        self.assertTrue(np.isnan(actual['diagnostics']['gradient'][0]).all())
        self.assertEqual(actual['mean'][0],expected['tree_mean'][0])
        np.testing.assert_allclose(actual['mean'][1:],expected['mean'][1:],rtol=1e-12,atol=1e-13)
        self.assertFalse(actual['diagnostics']['fallback'][1:].any())

    def test_permissive_condition_limit_collinear_does_not_crash(self):
        X=self.X.copy();X[:,3]=X[:,0]+X[:,1]
        Q=self.Q.copy();Q[:,3]=Q[:,0]+Q[:,1]
        m=mod.MIForestErrPDF('Regressor',dict(n_blocks=16,niter_max=1,n_jobs=1,
            random_state=19,store_leaf_stats=True,verbose=0)).fit(X,X[:,0]+2*X[:,1])
        for limit in (1e16,1e18):
            expected=m.predictLinear(Q,condition_limit=limit,return_diagnostics=True)
            actual=m.predictStat(Q,{'mean':True,'std':True},treeType='all',prediction='linear',condition_limit=limit,return_diagnostics=True)
            self.assertTrue(np.isfinite(actual['mean']).all())
            np.testing.assert_allclose(actual['mean'],expected['mean'],rtol=1e-10,atol=1e-11)



    def assert_statistics_equal(self, left, right):
        self.assertEqual(set(left),set(right))
        for key in left:
            if key=='trim_mean':
                # Existing NumPy mean reductions can round differently for a
                # singleton final batch (contiguous versus strided reduction).
                self.assertEqual(set(left[key]),set(right[key]))
                for fraction in left[key]:
                    np.testing.assert_allclose(left[key][fraction],right[key][fraction],rtol=1e-14,atol=1e-14)
            elif isinstance(left[key],dict):self.assert_statistics_equal(left[key],right[key])
            else:np.testing.assert_array_equal(left[key],right[key],err_msg=str(key))

    def test_public_batch_boundary_rounding_and_worker_independence(self):
        rng=np.random.default_rng(1)
        X=rng.random((2048,4)).astype('float32')
        y=X[:,0].astype(float)+2*X[:,1]+3*X[:,2]+rng.normal(size=len(X))
        Q=rng.random((37,4)).astype('float32')
        m=mod.MIForestErrPDF('Regressor',dict(block_sampling='historical',
            tree_fraction=.5/128,niter_max=1,n_jobs=1,random_state=1,
            verbose=0,fit_noise=False,store_leaf_stats=True),
            min_samples_leaf=1,min_samples_split=2,max_depth=None).fit(X,y)
        req=dict(mean=True,median=True,std=True,quantile=[.1,.3,.5,.7,.9],trim_mean=[.1])
        kw=dict(treeType='all',prediction='linear',return_diagnostics=True)
        def compare(a,b,exact=True,path=''):
            self.assertEqual(set(a),set(b))
            for key in a:
                name=path+str(key)
                if isinstance(a[key],dict):compare(a[key],b[key],exact,name+'/')
                elif not exact and (name=='std' or name.startswith('trim_mean/')):
                    left,right=np.asarray(a[key]),np.asarray(b[key])
                    np.testing.assert_array_equal(np.isnan(left),np.isnan(right))
                    self.assertTrue(np.all(np.abs(left-right)<=1e-14*np.maximum(1.,np.abs(left))))
                else:np.testing.assert_array_equal(a[key],b[key],err_msg=name)
        ref=m.predictStat(Q,req,prediction_jobs=1,chunk_rows=37,max_working_mb=32,**kw)
        for rows in (6,1):
            single=m.predictStat(Q,req,prediction_jobs=1,chunk_rows=rows,max_working_mb=32,**kw)
            compare(ref,single,False)
            for jobs in (2,3):
                compare(single,m.predictStat(Q,req,prediction_jobs=jobs,chunk_rows=rows,max_working_mb=32,**kw))
        m.optionsErrPDF['prediction_chunk_rows']=37
        old=m.predictStat(Q,req,**kw)
        for rows in (6,1):
            m.optionsErrPDF['prediction_chunk_rows']=rows
            compare(old,m.predictStat(Q,req,**kw),False)

    def test_public_scheduled_statistics_parity_and_single_traversal(self):
        request=dict(mean=True,median=True,std=True,quantile=[.1,.3,.5,.7,.9],trim_mean=[.1])
        for layout,repeats in [('fixed',2),('historical',1)]:
            options=dict(block_sampling=layout,n_blocks=8,niter_max=repeats,n_jobs=1,
                random_state=19,store_leaf_stats=True,verbose=0)
            if layout=='historical':options.update(n_blocks=None,tree_fraction=.5/8)
            m=mod.MIForestErrPDF('Regressor',options).fit(self.X,self.X[:,0]+2*self.X[:,1])
            expected=m.predictStat(self.Q,request,treeType='all',prediction='linear',return_diagnostics=True)
            m.optionsErrPDF['n_jobs']=8
            for workers in (1,2,4):
                with ExitStack() as stack:
                    stack.enter_context(patch.object(mod,'Parallel',side_effect=AssertionError('nested tree pool')))
                    calls=[stack.enter_context(patch.object(t,'apply',wraps=t.apply)) for block in m.block_trees_ for t in block]
                    actual=m.predictStat(self.Q,request,treeType='all',prediction='linear',return_diagnostics=True,
                        prediction_jobs=workers,chunk_rows=5,max_working_mb=4)
                    self.assertTrue(all(c.call_count==5 for c in calls))
                self.assert_statistics_equal(expected,actual)
                self.assertEqual(m.optionsErrPDF['n_jobs'],8)
                self.assertIsNotNone(m.block_trees_)

    def test_public_scheduled_requests_empty_inputs_and_duplicate_indices(self):
        import pandas as pd
        m=self.model();q=pd.DataFrame(self.Q,index=[7]*len(self.Q))
        for req,diag in [({'mean':True},False),({},True),({},False),({'std':False},True),
                         ({'quantile':[0.,.5,1.],'median':True},False),(None,False)]:
            for values in (q,q.iloc[:0]):
                expected=m.predictStat(values,req,treeType='all',prediction='linear',return_diagnostics=diag)
                actual=m.predictStat(values,req,treeType='all',prediction='linear',return_diagnostics=diag,
                    prediction_jobs=4,chunk_rows=5,max_working_mb=4)
                self.assert_statistics_equal(expected,actual)

    def test_public_scheduled_budget_plan_and_exact_internal_rows(self):
        m=self.model();request={'mean':True,'std':True}
        sizes=[];original=type(m)._combined_prediction_chunks
        def observe(self,data,**kw):
            for first,last,batch in original(self,data,**kw):
                sizes.append(last-first);yield first,last,batch
        plan=m._linear_prediction_plan(len(self.Q),4,4,5,4)
        self.assertEqual(plan['batch_rows'],5)
        with patch.object(type(m),'_combined_prediction_chunks',observe):
            m.predictStat(self.Q,request,treeType='all',prediction='linear',prediction_jobs=4,chunk_rows=5,max_working_mb=4)
        self.assertEqual(sorted(sizes),[1,5,5,5,5])
        tight=m._linear_prediction_plan(1000,4,4,50,.02)
        self.assertLess(tight['batch_rows'],50)
        self.assertLessEqual(tight['planned_scratch_bytes'],int(.02*1024**2))
        self.assertEqual(tight['per_worker_working_mb']*tight['effective_workers'],.02)

    def test_public_scheduled_invalid_options_and_mean_mode_refusal(self):
        m=self.model()
        for kw in [dict(prediction_jobs=0),dict(prediction_jobs=-1),dict(prediction_jobs=True),
                   dict(chunk_rows=0),dict(chunk_rows=True),dict(max_working_mb=0),
                   dict(max_working_mb=True),dict(max_working_mb=np.nan),dict(max_working_mb=1e-12)]:
            with self.assertRaises(ValueError):
                m.predictStat(self.Q,treeType='all',prediction='linear',**kw)
        for kw in [dict(prediction_jobs=1),dict(chunk_rows=5),dict(max_working_mb=64)]:
            with self.assertRaises(ValueError):m.predictStat(self.Q,treeType='all',**kw)
        for kw in [dict(treeType=-1),dict(treeType='all',ridge=-1),
                   dict(treeType='all',condition_limit=0),dict(treeType='all',return_diagnostics=1)]:
            with self.assertRaises(ValueError):
                m.predictStat(self.Q,prediction='linear',prediction_jobs=2,**kw)
        with self.assertRaises(ValueError):
            m.predictStat(self.Q,{'std2':True},treeType='all',prediction='linear',prediction_jobs=2)

    def test_public_scheduled_fallback_and_condition_limit(self):
        X=self.X.copy();Q=self.Q.copy();X[:,3]=X[:,2];Q[:,3]=Q[:,2]
        m=mod.MIForestErrPDF('Regressor',dict(n_blocks=16,niter_max=1,n_jobs=1,
            random_state=19,store_leaf_stats=True,verbose=0)).fit(X,X[:,0]+X[:,1])
        for ridge,limit in [(0.,1e10),(0.,1e18),(.1,1e10)]:
            kw=dict(treeType='all',prediction='linear',ridge=ridge,condition_limit=limit,return_diagnostics=True)
            expected=m.predictStat(Q,{'mean':True,'std':True},**kw)
            actual=m.predictStat(Q,{'mean':True,'std':True},prediction_jobs=4,chunk_rows=5,max_working_mb=4,**kw)
            self.assert_statistics_equal(expected,actual)
        self.assertTrue(np.isfinite(actual['mean']).all())

    def test_public_scheduled_affine_truth(self):
        m=self.model();kw=dict(treeType='all',prediction='linear',return_diagnostics=True)
        actual=m.predictStat(self.Q,{'mean':True,'std':True},prediction_jobs=4,chunk_rows=5,max_working_mb=4,**kw)
        np.testing.assert_allclose(actual['mean'],self.Q[:,0]+2*self.Q[:,1]+3*self.Q[:,2],rtol=0,atol=2e-6)
        np.testing.assert_allclose(actual['std'],0,rtol=0,atol=2e-6)

    def test_public_scheduled_bounded_submission_and_out_of_order(self):
        import concurrent.futures as cf
        import threading,time
        m=self.model();request=dict(mean=True,std=True,quantile=[.1,.5,.9])
        expected=m.predictStat(self.Q,request,treeType='all',prediction='linear')
        original=type(m)._predict_linear_statistics;real_executor=cf.ThreadPoolExecutor;real_wait=cf.wait
        pending=set();peak=[0];finished=[];lock=threading.Lock()
        class TrackingExecutor(real_executor):
            def submit(self,*args,**kwargs):
                future=super().submit(*args,**kwargs);pending.add(future);peak[0]=max(peak[0],len(pending))
                return future
        def tracking_wait(fs,**kw):
            done,rest=real_wait(fs,**kw)
            pending.difference_update(done)
            for future in done:self.assertIsNone(future.result())
            return done,rest
        def delayed(self,q,*args,**kw):
            if len(q):time.sleep(.03 if q[0,0]==self_Q[0,0] else .001)
            result=original(self,q,*args,**kw)
            if len(q):
                with lock:finished.append(float(q[0,0]))
            return result
        self_Q=self.Q
        with patch.object(cf,'ThreadPoolExecutor',TrackingExecutor),patch.object(cf,'wait',tracking_wait),patch.object(type(m),'_predict_linear_statistics',delayed):
            actual=m.predictStat(self.Q,request,treeType='all',prediction='linear',prediction_jobs=2,chunk_rows=5,max_working_mb=4)
        self.assert_statistics_equal(expected,actual)
        self.assertLessEqual(peak[0],2);self.assertFalse(pending)
        self.assertNotEqual(finished[0],float(self.Q[0,0]))

    def test_public_scheduled_worker_failure_cleanup_and_reuse(self):
        m=self.model();original=type(m)._predict_linear_statistics
        def broken(self,q,*args,**kw):
            if len(q) and q[0,0]==Q[0,0]:raise RuntimeError('injected scheduled failure')
            return original(self,q,*args,**kw)
        Q=self.Q
        with patch.object(type(m),'_predict_linear_statistics',broken):
            with self.assertRaisesRegex(RuntimeError,'injected scheduled failure'):
                m.predictStat(Q,{'std':True},treeType='all',prediction='linear',prediction_jobs=2,chunk_rows=5,max_working_mb=4)
        expected=m.predictStat(Q,{'std':True},treeType='all',prediction='linear')
        actual=m.predictStat(Q,{'std':True},treeType='all',prediction='linear',prediction_jobs=2,chunk_rows=5,max_working_mb=4)
        self.assert_statistics_equal(expected,actual)


    def test_public_scheduled_concurrent_calls_share_readonly_model(self):
        from concurrent.futures import ThreadPoolExecutor
        m=self.model();options=m.optionsErrPDF;before=dict(options)
        centroids=[tree._ri_leaf_stats['centroid'].copy() for block in m.block_trees_ for tree in block]
        q=self.Q.copy();q.flags.writeable=False
        request={'mean':True,'std':True,'median':True,'quantile':[.1,.9]}
        expected=m.predictStat(q,request,treeType='all',prediction='linear')
        def call(rows):
            return m.predictStat(q,request,treeType='all',prediction='linear',prediction_jobs=2,chunk_rows=rows,max_working_mb=4)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(call,rows) for rows in (4,7)]
            for future in futures:self.assert_statistics_equal(expected,future.result())
        self.assertIs(m.optionsErrPDF,options);self.assertEqual(m.optionsErrPDF,before)
        for original,tree in zip(centroids,[t for block in m.block_trees_ for t in block]):
            np.testing.assert_array_equal(original,tree._ri_leaf_stats['centroid'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=_source)
    p.add_argument('--serial-only',action='store_true',help='exclude the pre-existing multiworker test')
    a,remaining=p.parse_known_args();mod=load(a.source,'phase23_candidate')
    if a.serial_only:
        remaining += ['LocalConvolutionContracts.'+name for name in unittest.defaultTestLoader.getTestCaseNames(LocalConvolutionContracts)
            if name!='test_thread_reduction_order_and_single_job_dispatch']
    unittest.main(argv=[sys.argv[0]]+remaining,verbosity=2)
