"""Incremental multi-head decoding and a paired CPU benchmark on validation data."""
from hashlib import sha256
import json
import math
import statistics
import time

import torch

from config import DIM, HEADS, PAD, RESULTS, SEED, THREADS, read, save
from data import Corpus
from experiments import OUT
from generate import lexical, search, translate
from train import load_best, setup


class CachedTransformer:
    """Reuse projected source keys/values and the history of each retained beam."""

    def __init__(self, model):
        if model.training:
            raise ValueError('Incremental decoding requires model.eval()')
        self.model = model

    def encode(self, source):
        memory, allowed = self.model.encode(source)
        encoded = [allowed]
        for layer in self.model.dec:
            attention = layer.cross_attention
            encoded.extend([attention.heads(attention.k(memory)), attention.heads(attention.v(memory))])
        return tuple(encoded)

    @staticmethod
    def attend(attention, query, keys, values, mask):
        q = attention.heads(attention.q(query))
        logits = torch.matmul(q, keys.transpose(-1, -2)) / math.sqrt(DIM // HEADS)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        context = torch.matmul(weights, values).transpose(1, 2).reshape_as(query)
        return attention.out(context), weights

    def step(self, prefix, encoded, state):
        model = self.model
        position = prefix.size(1) - 1
        if (state is None and position) or (state is not None and state.size(-2) != position):
            raise ValueError('The cache must contain exactly the preceding positions')
        x = model.target(prefix[:, -1:]) * math.sqrt(DIM) + model.position[position:position + 1]
        allowed = prefix.ne(PAD)[:, None, None, :]
        layer_kv = []
        for i, layer in enumerate(model.dec):
            norm = layer.norms[0]
            query = layer.before(x, norm)
            attention = layer.self_attention
            key = attention.heads(attention.k(query))
            value = attention.heads(attention.v(query))
            if state is not None:
                key = torch.cat((state[:, 2*i], key), dim=2)
                value = torch.cat((state[:, 2*i+1], value), dim=2)
            layer_kv.extend((key, value))
            update, _ = self.attend(attention, query, key, value, allowed)
            x = layer.after(x, update, norm)
            norm = layer.norms[1]
            query = layer.before(x, norm)
            update, weights = self.attend(layer.cross_attention, query, encoded[2*i+1], encoded[2*i+2], encoded[0])
            x = layer.after(x, update, norm)
            norm = layer.norms[2]
            x = layer.after(x, layer.ff(layer.before(x, norm)), norm)
        logits = model.project(model.dec_norm(x)[:, -1])
        # search() reorders dimension zero by parent beam after each top-k selection.
        return logits, torch.stack(layer_kv, dim=1), weights.mean(1)


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@torch.inference_mode()
def compare_steps(model, cached, source, target):
    original, encoded = model.encode(source), cached.encode(source)
    state, largest = None, 0.
    for n in range(1, target.size(1) + 1):
        prefix = target[:, :n]
        logits, _, _ = model.step(prefix, original, None)
        other, state, _ = cached.step(prefix, encoded, state)
        torch.testing.assert_close(logits, other, atol=3e-5, rtol=1e-5)
        largest = max(largest, float((logits - other).abs().max()))
    return largest


@torch.inference_mode()
def check_parent_beams(model, cached, source):
    """Two inputs, each with four beams. Surviving children duplicate and reorder parents."""
    original = tuple(t.repeat_interleave(4, 0) for t in model.encode(source))
    encoded = tuple(t.repeat_interleave(4, 0) for t in cached.encode(source))
    prefix = torch.tensor([[1, 16], [1, 20], [1, 25], [1, 26], [1, 101], [1, 77], [1, 18], [1, 81]])
    _, state, _ = cached.step(prefix[:, :1], encoded, None)
    _, state, _ = cached.step(prefix, encoded, state)
    parents = torch.tensor([3, 3, 0, 1, 6, 7, 6, 4])
    children = torch.cat((prefix[parents], torch.arange(40, 48)[:, None]), dim=1)
    current, _, _ = cached.step(children, encoded, state.index_select(0, parents))
    expected, _, _ = model.step(children, original, None)
    torch.testing.assert_close(current, expected, atol=3e-5, rtol=1e-5)
    return float((current - expected).abs().max())


def benchmark():
    setup()
    val = Corpus('val')
    raw = load_best('T0')
    cached = CachedTransformer(raw)
    models = {'original': raw, 'cached': cached}
    steps = int(val.tgt_len[:8].min()) - 1
    error = compare_steps(raw, cached, val.src[:8], val.tgt[:8, :steps])
    parent_error = check_parent_beams(raw, cached, val.src[:2])
    src = next(iter(val.batches(size=40)))[1]
    assert search(raw, src, 4, .6) == search(cached, src, 4, .6)
    refs = [p[1] for p in val.pairs]
    published = read(RESULTS / 'selection.json')['decoding']['T0']['beam4_lp']
    reference, trials = None, []
    for name in ('original', 'cached', 'cached', 'original'):
        start = time.perf_counter()
        rows = translate(models[name], val, 'beam4_lp')
        seconds = time.perf_counter() - start
        if reference is None:
            reference = rows
        scores, _ = lexical([row['text'] for row in rows], refs)
        if name == 'original':
            assert all(abs(v - published[k]) < 1e-7 for k, v in scores.items())
        different = sum(a != b for a, b in zip(reference, rows, strict=True))
        trials.append(dict(method=name, seconds=seconds, examples=len(rows), scores=scores,
                           different=different, output_sha256=fingerprint(rows)))
        print(name, 'seconds', round(seconds, 3), 'different rows', different, flush=True)
    times = {k: statistics.mean(t['seconds'] for t in trials if t['method'] == k) for k in models}
    save(OUT / 'speed.json', dict(model='T0', epoch=8, split='val', beam=4, alpha=.6,
         batch=40, seed=SEED, threads=THREADS, warmup_batches=1, steps=steps,
         max_logit_error=error, parent_logit_error=parent_error, trials=trials,
         mean_seconds=times, speedup=times['original'] / times['cached'],
         checkpoint_sha256=read(RESULTS / 'runs/T0.json')['checkpoint_sha256']))


if __name__ == '__main__':
    benchmark()
