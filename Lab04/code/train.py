"""Train or resume each registered configuration, retaining its best validation checkpoint."""
import argparse
import copy
import math
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from config import (BATCH, CACHE, EPOCHS, PAD, RESULTS, RUNS, SEED, THREADS, TOKENIZER,
                    TRAIN_SOURCES, WEIGHTS, digest, read, save)
from data import Corpus
from models import model_for
from pathlib import Path


def setup():
    torch.set_num_threads(THREADS)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    os.replace(tmp, path)


def epoch_pass(model, corpus, optimizer=None, epoch=None, peak=None):
    training = optimizer is not None
    model.train(training)
    losses, tokens, examples, norms = 0., 0, 0, []
    steps = math.ceil(len(corpus.pairs) / BATCH)
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for number, (ids, src, tgt) in enumerate(corpus.batches(epoch), 1):
            if training:
                step = (epoch - 1) * steps + number
                lr = peak * min(step / steps, math.sqrt(steps / step))
                for group in optimizer.param_groups:
                    group['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
            hidden, _, _ = model.decode(tgt[:, :-1], model.encode(src))
            labels = tgt[:, 1:]
            valid = labels.ne(PAD)
            gold = labels[valid]
            logits = model.project(hidden[valid])
            loss_sum = F.cross_entropy(logits, gold, reduction='sum')
            if training:
                (loss_sum / gold.numel()).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                norms.append(float(norm))
                optimizer.step()
            losses += float(loss_sum.detach())
            tokens += gold.numel()
            examples += len(ids)
    stats = dict(nll=losses / tokens, tokens=tokens, examples=examples, seconds=time.perf_counter() - start)
    if training:
        stats.update(lr_last=lr, gradient_mean=float(np.mean(norms)), gradient_p95=float(np.quantile(norms, .95)),
                     gradient_max=max(norms), clipped_fraction=sum(x > 1 for x in norms) / len(norms))
    return stats


def run(key, train, val):
    setup()
    model = model_for(key)
    peak = RUNS[key][1]
    optimizer = torch.optim.Adam(model.parameters(), lr=peak, betas=(.9, .98))
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    resume, best_path = WEIGHTS / f'{key}.resume.pt', WEIGHTS / f'{key}.pt'
    summary = RESULTS / 'runs' / f'{key}.json'
    protocol = dict(id=key, architecture=RUNS[key][0], peak_lr=peak, seed=SEED, epochs=EPOCHS, batch=BATCH,
                    threads=torch.get_num_threads(), sources={p: digest(Path('code') / p) for p in TRAIN_SOURCES},
                    data_manifest=digest(RESULTS / 'data.json'), tokenizer=digest(TOKENIZER))
    if summary.exists() and best_path.exists():
        existing = read(summary)
        if existing['protocol'] == protocol and existing['checkpoint_sha256'] == digest(best_path):
            print(f'{key} already complete', flush=True)
            return
        raise RuntimeError(f'{key}: existing result uses different code or assets; use a fresh directory')
    history, best, best_loss = [], None, math.inf
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['protocol'] != protocol:
            raise RuntimeError('Resume fingerprint differs; use a fresh directory')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        history, best, best_loss = state['history'], state['best'], state['best_loss']
        print(f'{key} resumes after epoch {len(history)}', flush=True)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        train_stats = epoch_pass(model, train, optimizer, epoch, peak)
        val_stats = epoch_pass(model, val)
        history.append(dict(epoch=epoch, train=train_stats, val=val_stats))
        if val_stats['nll'] < best_loss:
            best, best_loss = copy.deepcopy(model.state_dict()), val_stats['nll']
        save_checkpoint(resume, dict(protocol=protocol, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(), history=history, best=best, best_loss=best_loss))
        print(f"{key} {epoch}/{EPOCHS} train={train_stats['nll']:.4f} val={val_stats['nll']:.4f} "
              f"train_s={train_stats['seconds']:.1f}", flush=True)
    best_epoch = min(history, key=lambda h: (h['val']['nll'], h['epoch']))['epoch']
    save_checkpoint(best_path, best)
    save(summary, dict(protocol=protocol, parameters=sum(p.numel() for p in model.parameters()),
         best_epoch=best_epoch, best_val_nll=best_loss, checkpoint_sha256=digest(best_path), history=history,
         train_seconds=sum(row['train']['seconds'] for row in history),
         validation_seconds=sum(row['val']['seconds'] for row in history)))


def load_best(key):
    path = WEIGHTS / f'{key}.pt'
    info = read(RESULTS / 'runs' / f'{key}.json')
    if digest(path) != info['checkpoint_sha256']:
        raise ValueError(f'Checkpoint fingerprint mismatch: {key}')
    model = model_for(key)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', choices=RUNS)
    args = parser.parse_args()
    if (RESULTS / 'selection.json').exists():
        raise SystemExit('Selection is already frozen; use a fresh directory for retraining')
    setup()
    train_data, val_data = Corpus('train'), Corpus('val')
    for key in args.runs:
        run(key, train_data, val_data)
