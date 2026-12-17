"""Small regression tests for the second round. No downloads or saved results needed."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from cached import CachedTransformer, check_parent_beams, compare_steps
from compare import corpus_bleu, paired_changes
from config import BOS, EOS, PAD, VOCAB
from experiments import LARGE_VOCAB, SMOOTHING, smoothed_epoch, vocabulary
from generate import bleu
from models import model_for
from train import setup


class OptimizationChecks(unittest.TestCase):
    def setUp(self):
        setup()
        self.src = torch.tensor([[BOS, 38, 22, EOS], [BOS, 64, EOS, PAD]])
        self.tgt = torch.tensor([[BOS, 17, 81, EOS], [BOS, 52, EOS, PAD]])

    def test_cache_with_shared_parents(self):
        for key in ('T0', 'T1'):
            model = model_for(key).eval()
            cached = CachedTransformer(model)
            compare_steps(model, cached, self.src, self.tgt[:, :-1])
            check_parent_beams(model, cached, self.src)
            with self.assertRaises(ValueError):
                cached.step(self.tgt[:, :2], cached.encode(self.src), None)

    def test_smoothing_loss_and_gradient(self):
        batch = SimpleNamespace(pairs=[0, 1], batches=lambda _: [([0, 1], self.src, self.tgt)])
        model = model_for('R1').train()
        other = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=.002)
        rng = torch.get_rng_state()
        measured = smoothed_epoch(model, batch, optimizer, 1, .002)
        torch.set_rng_state(rng)  # Give both implementations identical dropout masks.
        logits = other(self.src, self.tgt[:, :-1]).flatten(0, 1)
        gold = self.tgt[:, 1:].reshape(-1)
        expected = F.cross_entropy(logits, gold, ignore_index=PAD, label_smoothing=SMOOTHING)
        hard = F.cross_entropy(logits, gold, ignore_index=PAD)
        self.assertEqual(measured['tokens'], 5)
        self.assertAlmostEqual(measured['objective'], expected.item(), places=5)
        self.assertAlmostEqual(measured['nll'], hard.item(), places=5)
        expected.backward()
        torch.nn.utils.clip_grad_norm_(other.parameters(), 1.)
        for a, b in zip(model.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def test_vocabulary_restored(self):
        for key in ('R1', 'T0'):
            with vocabulary('bpe'):
                output = model_for(key)(self.src, torch.tensor([[BOS, LARGE_VOCAB-1], [BOS, 77]]))
                self.assertEqual(output.shape[-1], LARGE_VOCAB)
            self.assertEqual(model_for(key).target.num_embeddings, VOCAB)

    def test_paired_scores(self):
        refs = ['The man in a gray coat walks away.', 'Two people are running.']
        strings = ['The man in a gray coat.', 'Three people are running.']
        metric = bleu(4)
        stats = np.asarray(metric._extract_corpus_statistics(strings, [refs]), dtype=np.int64)
        self.assertAlmostEqual(corpus_bleu(stats), metric.corpus_score(strings, [refs]).score)
        sample = dict(outputs=strings, stats=stats, rougeL=np.array([.5, .6]), bert_f1=np.array([.7, .8]))
        for interval in paired_changes(sample, sample).values():
            self.assertEqual(interval, dict(delta=0., low95=0., high95=0.))


if __name__ == '__main__':
    unittest.main(verbosity=2)
