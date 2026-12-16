"""Second-round training. The original training sources and run records stay versioned."""
import argparse
import copy
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import data
import models
from config import (BATCH, EPOCHS, PAD, RESULTS, RUNS, SEED, THREADS, TOKENIZER, TRAIN_SOURCES,
                    VOCAB, WEIGHTS, digest, read, save)
from train import epoch_pass, load_best, save_checkpoint, setup

OUT = RESULTS / 'optimization'
STORE = WEIGHTS / 'optimization'
LARGE_TOKENIZER = STORE / 'bpe2048.model'
LARGE_VOCAB = 2048
FAMILIES = ('R1', 'T0')
EXTENSIONS = ('long', 'smooth')
CANDIDATES = ('base', *EXTENSIONS)
SEEDS = (SEED, SEED + 1, SEED + 2)
REPLICATES = {f'seed{s}': s for s in SEEDS[1:]}
TRIALS = (*EXTENSIONS, *REPLICATES, 'bpe')
LIMIT = 20
PATIENCE = 3
SMOOTHING = 0.1


def run_path(key, variant):
    return OUT / 'runs' / f'{key}_{variant}.json'


def checkpoint_path(key, variant):
    if variant == 'base':
        return WEIGHTS / f'{key}.pt'
    return STORE / f'{key}_{variant}.pt'


@contextmanager
def vocabulary(variant):
    """Scope the alternate BPE to this worker, keeping the archived baseline modules intact."""
    previous = data.TOKENIZER, data.VOCAB, data.RESULTS, models.VOCAB
    if variant == 'bpe':
        data.TOKENIZER, data.VOCAB = LARGE_TOKENIZER, LARGE_VOCAB
        data.RESULTS, models.VOCAB = OUT / 'bpe', LARGE_VOCAB
    try:
        yield
    finally:
        data.TOKENIZER, data.VOCAB, data.RESULTS, models.VOCAB = previous


def prepare_bpe():
    STORE.mkdir(parents=True, exist_ok=True)
    manifest = OUT / 'bpe' / 'data.json'
    if not (manifest.exists() and LARGE_TOKENIZER.exists()
            and digest(LARGE_TOKENIZER) == read(manifest)['tokenizer_sha256']):
        with vocabulary('bpe'):
            data.prepare()
    alternate, original = read(manifest), read(RESULTS / 'data.json')
    assert alternate['vocabulary'] == LARGE_VOCAB and alternate['fitted_on'] == 'train'
    assert alternate['sha256'] == original['sha256']
    print('BPE verified', alternate['token_counts']['train'], flush=True)


def load_trial(key, variant):
    if variant == 'base':
        return load_best(key)
    path = checkpoint_path(key, variant)
    record = read(run_path(key, variant))
    if digest(path) != record['checkpoint_sha256']:
        raise ValueError(f'Unverified checkpoint for {key}/{variant}')
    with vocabulary(variant):
        model = models.model_for(key)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def smoothed_epoch(model, corpus, optimizer, epoch, peak):
    """Use the original batch schedule. Report both the actual objective and hard-label NLL."""
    model.train()
    steps = math.ceil(len(corpus.pairs) / BATCH)
    total_loss, nll, tokens, examples, norms = 0., 0., 0, 0, []
    start = time.perf_counter()
    for batch, (ids, src, tgt) in enumerate(corpus.batches(epoch), 1):
        step = (epoch - 1) * steps + batch
        lr = peak * min(step / steps, math.sqrt(steps / step))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        features, _, _ = model.decode(tgt[:, :-1], model.encode(src))
        labels = tgt[:, 1:]
        valid = labels.ne(PAD)
        gold = labels[valid]
        logp = F.log_softmax(model.project(features[valid]), dim=-1)
        hard = F.nll_loss(logp, gold, reduction='sum')
        loss = (1 - SMOOTHING) * hard - SMOOTHING * logp.mean(-1).sum()
        (loss / gold.numel()).backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)))
        optimizer.step()
        total_loss += float(loss.detach())
        nll += float(hard.detach())
        tokens += gold.numel()
        examples += len(ids)
    return dict(nll=nll / tokens, objective=total_loss / tokens, examples=examples, tokens=tokens,
                seconds=time.perf_counter() - start, lr_last=lr, gradient_mean=float(np.mean(norms)),
                gradient_p95=float(np.quantile(norms, .95)), gradient_max=max(norms),
                clipped_fraction=sum(x > 1 for x in norms) / len(norms))


def protocol(key, variant):
    parent = read(RESULTS / 'runs' / f'{key}.json')
    manifest_path = OUT / 'bpe' / 'data.json' if variant == 'bpe' else RESULTS / 'data.json'
    tokenizer = LARGE_TOKENIZER if variant == 'bpe' else TOKENIZER
    manifest = read(manifest_path)
    assert digest(tokenizer) == manifest['tokenizer_sha256']
    assert parent['protocol']['sources'] == {p: digest(Path('code') / p) for p in TRAIN_SOURCES}
    extended = variant in EXTENSIONS
    return dict(model=key, variant=variant, seed=REPLICATES.get(variant, SEED), order_seed=SEED,
                batch=BATCH, threads=THREADS, peak=RUNS[key][1], smoothing=SMOOTHING if variant == 'smooth' else 0.,
                start_epoch=EPOCHS if extended else 0, max_epoch=LIMIT if extended else EPOCHS,
                patience=PATIENCE if extended else None, sources=parent['protocol']['sources'],
                training_code=digest(Path(__file__)), data_manifest=digest(manifest_path),
                vocabulary=manifest['vocabulary'], tokenizer=digest(tokenizer),
                starting_checkpoint=parent['checkpoint_sha256'] if extended else None)


def original_state(key, spec):
    parent = read(RESULTS / 'runs' / f'{key}.json')
    state = torch.load(WEIGHTS / f'{key}.resume.pt', map_location='cpu', weights_only=True)
    if state['history'] != parent['history'] or state['protocol'] != parent['protocol']:
        raise ValueError(f'{key} continuation requires matching original optimizer and history')
    assert parent['best_epoch'] == EPOCHS and parent['protocol']['data_manifest'] == spec['data_manifest']
    published = load_best(key).state_dict()
    assert all(torch.equal(t, state['model'][name]) for name, t in published.items())
    return state


def fit(key, variant, train, val):
    setup()
    spec = protocol(key, variant)
    path, summary = checkpoint_path(key, variant), run_path(key, variant)
    resume = path.with_suffix('.resume.pt')
    if summary.exists() and path.exists():
        recorded = read(summary)
        if recorded['protocol'] == spec and digest(path) == recorded['checkpoint_sha256']:
            print(key, variant, 'already complete', flush=True)
            return
        raise ValueError('Existing trial differs. Use a fresh run directory.')
    torch.manual_seed(spec['seed'])
    model = models.model_for(key)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec['peak'], betas=(.9, .98))
    history, best, best_loss, best_epoch = [], None, math.inf, 0
    if resume.exists() or variant in EXTENSIONS:
        if resume.exists():
            state = torch.load(resume, map_location='cpu', weights_only=True)
            if state['protocol'] != spec:
                raise ValueError(f'{resume} has a different protocol')
        else:
            state = original_state(key, spec)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        history, best, best_loss = state['history'], state['best'], state['best_loss']
        best_epoch = min(history, key=lambda r: r['val']['nll'])['epoch']
    step = smoothed_epoch if variant == 'smooth' else epoch_pass
    for epoch in range(len(history) + 1, spec['max_epoch'] + 1):
        if spec['patience'] and len(history) - best_epoch >= spec['patience']:
            break
        train_stats = step(model, train, optimizer, epoch, spec['peak'])
        val_stats = epoch_pass(model, val)
        for stats, corpus in ((train_stats, train), (val_stats, val)):
            assert stats['examples'] == len(corpus.pairs)
            assert stats['tokens'] == int(corpus.tgt_len.sum()) - len(corpus.pairs)
            assert math.isfinite(stats['nll']) and stats['nll'] > 0
        history.append(dict(epoch=epoch, train=train_stats, val=val_stats))
        if val_stats['nll'] < best_loss:
            best_loss, best_epoch = val_stats['nll'], epoch
            best = copy.deepcopy(model.state_dict())
        save_checkpoint(resume, dict(protocol=spec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     rng=torch.get_rng_state(), history=history, best=best, best_loss=best_loss))
        print(f"{key}/{variant} {epoch}/{spec['max_epoch']} train={train_stats['nll']:.4f} "
              f"val={val_stats['nll']:.4f} train_s={train_stats['seconds']:.1f}", flush=True)
    save_checkpoint(path, best)
    save(summary, dict(protocol=spec, parameters=sum(p.numel() for p in model.parameters()),
                       best_epoch=best_epoch, best_val_nll=best_loss, checkpoint_sha256=digest(path),
                       history=history, stopped_early=len(history) < spec['max_epoch'],
                       extra_train_seconds=sum(row['train']['seconds'] for row in history[spec['start_epoch']:])))


def train_trials(key, variants):
    if (OUT / 'selection.json').exists():
        raise SystemExit('Second-round selection already frozen. Use a fresh directory.')
    setup()
    STORE.mkdir(parents=True, exist_ok=True)
    train, val = data.Corpus('train'), data.Corpus('val')
    for variant in variants:
        with vocabulary(variant):
            if variant == 'bpe':
                alternate = data.Corpus('train')
                # Fix example groupings as well as the epoch shuffle when subword lengths change.
                alternate.lengths = train.lengths
                fit(key, variant, alternate, data.Corpus('val'))
            else:
                fit(key, variant, train, val)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=(*FAMILIES, 'prepare'))
    parser.add_argument('--variants', nargs='+', choices=TRIALS, default=TRIALS)
    args = parser.parse_args()
    if args.model == 'prepare':
        prepare_bpe()
    else:
        train_trials(args.model, args.variants)
