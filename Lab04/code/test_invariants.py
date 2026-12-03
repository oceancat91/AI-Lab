"""Synthetic positive/negative controls before training or opening the test set."""
import unittest
from unittest.mock import patch

import torch

from config import BOS, EOS, PAD, RESULTS, RUNS, save
from data import raw_pairs
from generate import lexical, rouge_l, search
from models import model_for
from train import setup


class Checks(unittest.TestCase):
    def setUp(self):
        setup()
        self.src = torch.tensor([[BOS, 80, 95, EOS], [BOS, 28, EOS, PAD]])
        self.tgt = torch.tensor([[BOS, 70, 30], [BOS, 50, 40]])

    def test_closed_test_split(self):
        with patch('pathlib.Path.is_file', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'Freeze'):
                raw_pairs('test')

    def test_relative_parameter_budget(self):
        sizes = {k: sum(p.numel() for p in model_for(k).parameters()) for k in RUNS}
        self.assertLess(abs(sizes['T0'] / sizes['R0'] - 1), .1)
        self.assertEqual(sizes['T0'], sizes['T0L'])
        self.assertEqual(sizes['R1'], sizes['R1L'])

    def test_encoder_padding_invariance(self):
        extra = torch.nn.functional.pad(self.src, (0, 3), value=PAD)
        for key in ('R0', 'R1', 'R2', 'T0', 'T1'):
            model = model_for(key).eval()
            torch.testing.assert_close(model(self.src, self.tgt), model(extra, self.tgt), atol=5e-6, rtol=2e-5)

    def test_decoder_future_invariance(self):
        altered = self.tgt.clone()
        altered[:, 2] = 129
        for key in ('T0', 'T1'):
            model = model_for(key).eval()
            torch.testing.assert_close(model(self.src, self.tgt)[:, :2], model(self.src, altered)[:, :2])
            self.assertFalse(torch.allclose(model(self.src, self.tgt)[:, 2], model(self.src, altered)[:, 2]))

    def test_attention_normalization(self):
        for key in ('R1', 'R2', 'T0', 'T1'):
            model = model_for(key).eval()
            _, _, weights = model.decode(self.tgt, model.encode(self.src))
            torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3))
            self.assertEqual(weights[1, :, -1].abs().max().item(), 0.)

    def test_step_vs_teacher_forcing_and_gradients(self):
        for key in ('R0', 'R1', 'R2', 'T0', 'T1'):
            model = model_for(key).eval()
            enc = model.encode(self.src)
            state, outputs = None, []
            for n in range(1, self.tgt.size(1) + 1):
                logits, state, _ = model.step(self.tgt[:, :n], enc, state)
                outputs.append(logits)
            y = model(self.src, self.tgt)
            torch.testing.assert_close(torch.stack(outputs, 1), y, atol=4e-6, rtol=3e-5)
            y.mean().backward()
            self.assertGreater(model.source.weight.grad.abs().sum().item(), 0)

    def test_separate_inputs_and_stopping(self):
        for key in ('R1', 'T0'):
            model = model_for(key).eval()
            with torch.no_grad():
                model.bias[EOS] = 100
            for beam, alpha in [(1, 0.), (4, .6)]:
                self.assertEqual(search(model, self.src, beam, alpha, 6), [([], True), ([], True)])
            with torch.no_grad():
                model.bias[EOS] = -100
                model.bias[99] = 100
            self.assertEqual(search(model, self.src, 1, 0., 3), [([99]*3, False), ([99]*3, False)])

    def test_metrics_controls(self):
        ref = ['A woman holds a white ball.', 'There are three young children.']
        scores, _ = lexical(ref, ref)
        for name in ('bleu1', 'bleu2', 'bleu4'):
            self.assertAlmostEqual(scores[name], 100)
        self.assertEqual(scores['rougeL'], 1.)
        self.assertEqual(rouge_l('', ref[0]), 0)
        self.assertAlmostEqual(rouge_l('a b c', 'a d c'), 2/3)
        swapped, _ = lexical(ref[::-1], ref)
        self.assertLess(swapped['bleu4'], 20)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    save(RESULTS / 'invariants.json', dict(passed=True, tests=result.testsRun,
         parameters={k: sum(p.numel() for p in model_for(k).parameters()) for k in RUNS}))
