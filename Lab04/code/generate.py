"""Autoregressive decoding, lexical metrics and validation-only model selection."""
import math
from functools import lru_cache

import torch
from sacrebleu.metrics import BLEU

from config import BOS, CACHE, DECODERS, EOS, MAX_OUTPUT, PAD, RESULTS, RUNS, digest, read, save
from data import Corpus
from train import load_best, setup


@torch.inference_mode()
def search(model, source, beam=1, alpha=0., limit=MAX_OUTPUT):
    batch = len(source)
    encoded = tuple(t.repeat_interleave(beam, 0) for t in model.encode(source))
    prefix = torch.full((batch * beam, 1), BOS, dtype=torch.long)
    scores = torch.full((batch, beam), -torch.inf)
    scores[:, 0] = 0
    lengths = torch.zeros((batch, beam), dtype=torch.long)
    ended = torch.zeros((batch, beam), dtype=torch.bool)
    state = None
    offsets = torch.arange(batch)[:, None] * beam
    for _ in range(limit):
        logits, state, _ = model.step(prefix, encoded, state)
        logp = logits.log_softmax(-1).reshape(batch, beam, -1)
        logp[:, :, PAD] = logp[:, :, BOS] = -torch.inf
        logp.masked_fill_(ended[:, :, None], -torch.inf)
        logp[:, :, EOS] = torch.where(ended, 0., logp[:, :, EOS])
        totals = scores[:, :, None] + logp
        new_len = lengths + (~ended).long()
        penalty = ((5 + new_len.float()) / 6).pow(alpha)
        ranks = totals / penalty[:, :, None]
        picks = ranks.flatten(1).topk(beam, dim=1).indices
        parent, token = picks // logits.size(-1), picks % logits.size(-1)
        scores = totals.flatten(1).gather(1, picks)
        lengths = new_len.gather(1, parent)
        ended = ended.gather(1, parent) | token.eq(EOS)
        indices = (offsets + parent).flatten()
        prefix = torch.cat((prefix.index_select(0, indices), token.reshape(-1, 1)), dim=1)
        if state is not None:
            state = state.index_select(0, indices)
        if ended.all():
            break
    result = []
    for row in prefix[::beam, 1:].tolist():
        done = EOS in row
        result.append((row[:row.index(EOS)] if done else row, done))
    return result


@lru_cache
def bleu(order):
    return BLEU(max_ngram_order=order, tokenize='13a', smooth_method='exp', force=True)


def rouge_l(candidate, reference):
    # Use the same cased 13a token boundaries as BLEU. Average F1 over sentences.
    a, b = (bleu(4).tokenizer(s).split() for s in (candidate, reference))
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for i, other in enumerate(b):
            current.append(previous[i] + 1 if token == other else max(previous[i + 1], current[-1]))
        previous = current
    return 2 * previous[-1] / max(1, len(a) + len(b))


def lexical(hypotheses, references):
    scores = {f'bleu{n}': bleu(n).corpus_score(hypotheses, [references]).score for n in (1, 2, 4)}
    per_row = [rouge_l(h, r) for h, r in zip(hypotheses, references, strict=True)]
    scores['rougeL'] = sum(per_row) / len(per_row)
    return scores, per_row


def translate(model, corpus, decoder):
    predictions = []
    settings = DECODERS[decoder] if isinstance(decoder, str) else decoder
    for ids, src, _ in corpus.batches(size=40):
        items = search(model, src, *settings)
        predictions.extend(dict(index=i, text=corpus.sp.decode(tokens), tokens=tokens, eos=done)
                           for i, (tokens, done) in zip(ids, items, strict=True))
    assert [p['index'] for p in predictions] == list(range(len(corpus.pairs)))
    return predictions


def select():
    setup()
    val = Corpus('val')
    references = [p[1] for p in val.pairs]
    candidates, decoding, winners = {}, {}, {}
    for key in RUNS:
        info = read(RESULTS / 'runs' / f'{key}.json')
        outputs = translate(load_best(key), val, 'greedy')
        metrics, _ = lexical([p['text'] for p in outputs], references)
        candidates[key] = dict(metrics=metrics, val_nll=info['best_val_nll'], epoch=info['best_epoch'],
                               checkpoint_sha256=info['checkpoint_sha256'])
        print(f"validation {key}: BLEU-4 {metrics['bleu4']:.2f}", flush=True)
    for family in ('R', 'T'):
        key = min([k for k in candidates if k.startswith(family)],
                  key=lambda k: (-candidates[k]['metrics']['bleu4'], candidates[k]['val_nll'], k))
        model = load_best(key)
        sweep = {'greedy': candidates[key]['metrics']}
        for method in ('beam4', 'beam4_lp'):
            outputs = translate(model, val, method)
            sweep[method], _ = lexical([p['text'] for p in outputs], references)
        decoding[key] = sweep
        method = max(DECODERS, key=lambda m: sweep[m]['bleu4'])
        winners[family] = dict(run=key, decoder=method)
        print(f'{family} selected {key}/{method}', flush=True)
    save(RESULTS / 'selection.json', dict(split='val', pairs=len(references), candidates=candidates,
         decoding=decoding, winners=winners, base_systems=['R0/greedy', 'T0/greedy']))


if __name__ == '__main__':
    if (RESULTS / 'selection.json').exists():
        raise SystemExit('Selection already frozen')
    select()
