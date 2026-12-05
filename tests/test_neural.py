import hashlib
import json
import unittest
import numpy as np
from numpy.testing import assert_allclose
from lab.physics import ROOT,load_source
from lab.networks import (conv,forecast,gelu,encoder,native_results,reconstruct,single_inference,transpose_conv,weights)
from lab.neural_control import Observer,D,SCALE,trajectory,measure,Plant,features
from neural.export_weights import read_weights

class NeuralChecks(unittest.TestCase):
    def test_real_checkpoints_and_archived_metric(self):
        hashes=json.loads((ROOT/"neural"/"checkpoints.json").read_text())
        for key,h in hashes.items():
            w=weights(key);self.assertEqual(hashlib.sha256((ROOT/"upstream"/"models"/(key+".pt")).read_bytes()).hexdigest(),h)
            self.assertTrue(all(a.dtype==np.float32 and np.isfinite(a).all() for a in w.values()))
            with self.assertRaises(ValueError):read_weights(key,'wrong')
        self.assertEqual(sum(a.size for a in weights("best_masked_dynamics").values()),408785)
        self.assertEqual(sum(a.size for a in weights("hamiltonian_nn_best").values()),47875)
        r=native_results();self.assertAlmostEqual(r['forecast']['rmse'],.15628957748413086,places=6)
        self.assertTrue(r['cnn']['curves'][0]['preview'])
        self.assertLess(r['forecast']['persistence'],r['forecast']['rmse'])
    def test_cnn_convolution_conventions(self):
        rng=np.random.default_rng(77)
        h=rng.normal(size=(2,3,8)).astype('f4')
        for transpose in (False,True):
            w=rng.normal(size=(3,4,4) if transpose else (4,3,5)).astype('f4');b=rng.random(4).astype('f4')
            actual=(transpose_conv(h,{'a.weight':w,'a.bias':b},'a') if transpose else conv(h,{'a.weight':w,'a.bias':b},'a',2,2))
            out=np.zeros_like(actual)
            for n in range(2):
                for j in range(4):
                    for s in range(out.shape[-1]):
                        out[n,j,s]=b[j]
                        for i in range(3):
                            for k in range(w.shape[-1]):
                                index=(s+1-k)/2 if transpose else s*2+k-2
                                if 0<=index<8 and int(index)==index:
                                    out[n,j,s]+=h[n,i,int(index)]*(w[i,j,k] if transpose else w[j,i,k])
            assert_allclose(actual,out,atol=2e-6)
    def test_native_interactive_inputs(self):
        a=single_inference(dict(task="mask",curve=0,start=0));b=single_inference(dict(task="mask",curve=0,start=21))
        self.assertGreater(np.max(np.abs(np.array(a['pred'])-b['pred'])),1e-5);self.assertTrue(all(x==.5 for x in a['input'][:21]))
        f=single_inference(dict(task="forecast",setting=0,time=0));r=native_results()
        assert_allclose(f['pred'],r['forecast']['pred'][0][0],atol=2e-6)
        for bad in [dict(task="mask",curve=-1,start=2),dict(task="forecast",setting=0,time=10)]:
            with self.assertRaises(ValueError):single_inference(bad)
    def test_causal_control_and_ablations(self):
        c=load_source();o=Observer(c);res=trajectory(c,12,500,o,n=4)
        for row in res['rows']['Direct neural']:
            estimate=o.predict(np.array(row['features']),'trained')*SCALE
            assert_allclose(estimate,row['estimate'],atol=2e-5)
            assert_allclose(np.clip(np.sum(row['attribution'],axis=0)+row['intercept'],-SCALE,SCALE),estimate,atol=2e-5)
            assert_allclose(row['estimated_H'],c+estimate@D,atol=2e-5)
            assert_allclose(row['implemented_H'],c+(np.array(row['command'])+row['drift'])@D)
            assert_allclose(row['command'],np.clip(row['prior_command']-.84*estimate,-SCALE,SCALE),atol=2e-5)
        for k in range(1,4):
            prev=res['rows']['Direct neural'][k-1];cur=res['rows']['Direct neural'][k]
            assert_allclose(prev['command'],cur['prior_command'])
        self.assertEqual(res['scores']['Physics grid']['candidates'],4*343)
        self.assertEqual(res['scores']['Neural + physics']['candidates'],4*27)
        self.assertEqual(res['scores']['Direct neural']['candidates'],0)
        self.assertFalse(np.allclose(res['rows']['Direct raw'][0]['estimate'],res['rows']['Direct neural'][0]['estimate']))
    def test_independent_refits_and_benchmark(self):
        r=json.loads((ROOT/"results/phase3/demo/neural_feedback.json").read_text());b=r['benchmark']
        self.assertEqual(len(b['seeds']),12);self.assertEqual(b['test_systems'],96)
        for row in r['rows']['Direct neural']:
            self.assertEqual(row['audit_rank'],100);self.assertEqual(len(row['audit_H']),100)
            self.assertGreater(np.linalg.norm(np.array(row['audit_H'])-row['implemented_H']),0)
        for m,v in b['aggregate'].items():
            assert_allclose(v['rms'],np.sqrt(np.mean([s['scores'][m]['rms']**2 for s in b['seeds']])))
        self.assertEqual(np.count_nonzero(D.any(axis=0)),28)
