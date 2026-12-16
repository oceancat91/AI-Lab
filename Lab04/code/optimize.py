"""Validation, selection and fixed-system evaluation for the second round."""
import argparse
import statistics
from pathlib import Path

from cached import CachedTransformer, benchmark, fingerprint
from config import RESULTS, digest, read, save
from data import Corpus
from experiments import (CANDIDATES, FAMILIES, OUT, REPLICATES, TRIALS, checkpoint_path,
                         load_trial, run_path, vocabulary)
from generate import bleu, lexical, translate
from train import setup

ALPHAS = (.6, 1.0)
CONTROL = ('base', *REPLICATES, 'bpe')


def validation_path(key, variant):
    return OUT / 'validation' / f'{key}_{variant}.json'


def repeated_fourgram(tokens):
    grams = [tuple(tokens[i:i+4]) for i in range(len(tokens) - 3)]
    return len(grams) != len(set(grams))


def measure(model, val, setting, compare_cache):
    references = [pair[1] for pair in val.pairs]
    rows = translate(model, val, setting)
    record = dict(examples=len(rows), output_sha256=fingerprint(rows))
    if compare_cache:
        cached_rows = translate(CachedTransformer(model), val, setting)
        record['cached_sha256'] = fingerprint(cached_rows)
        record['cache_differences'] = sum(a != b for a, b in zip(rows, cached_rows, strict=True))
    hypotheses = [row['text'] for row in rows]
    scores, _ = lexical(hypotheses, references)
    tokens = [bleu(4).tokenizer(s).split() for s in hypotheses]
    ref_count = sum(len(bleu(4).tokenizer(s).split()) for s in references)
    record.update(scores=scores, length_ratio=sum(map(len, tokens)) / ref_count,
                  repeated_sentences=sum(map(repeated_fourgram, tokens)),
                  missing_eos=sum(not row['eos'] for row in rows))
    return record


def validate(key, variant):
    from audit_optimization import check_run

    if variant != 'base':
        check_run(key, variant)
    run = RESULTS / 'runs' / f'{key}.json' if variant == 'base' else run_path(key, variant)
    detail = read(run)
    path = validation_path(key, variant)
    versions = {name: digest(Path('code') / name) for name in ('cached.py', 'generate.py', 'optimize.py')}
    signature = dict(key=key, variant=variant, split='val', run_sha256=digest(run), sources=versions,
                     epoch=detail['best_epoch'], parameters=detail['parameters'],
                     checkpoint_sha256=detail['checkpoint_sha256'])
    if digest(checkpoint_path(key, variant)) != signature['checkpoint_sha256']:
        raise ValueError(f'Checkpoint mismatch for {key}/{variant}')
    if path.exists() and read(path)['signature'] == signature:
        return
    with vocabulary(variant):
        val = Corpus('val')
        model = load_trial(key, variant)
        metrics = {}
        if variant in CONTROL:
            metrics['greedy'] = measure(model, val, 'greedy', False)
        if variant in CANDIDATES:
            for alpha in ALPHAS:
                metrics[str(alpha)] = measure(model, val, (4, alpha), key == 'T0')
        if variant == 'base':
            expected = read(RESULTS / 'selection.json')['decoding'][key]
            for name, original in [('greedy', 'greedy'), ('0.6', 'beam4_lp')]:
                for score, value in expected[original].items():
                    assert abs(metrics[name]['scores'][score] - value) < 1e-7
        save(path, dict(signature=signature, metrics=metrics))
    print(key, variant, 'validation BLEU-4',
          {name: round(row['scores']['bleu4'], 3) for name, row in metrics.items()}, flush=True)


def summarize(key):
    trials = {variant: read(validation_path(key, variant)) for variant in ('base', *TRIALS)}
    seeds = [trials[v]['metrics']['greedy']['scores']['bleu4'] for v in ('base', *REPLICATES)]
    candidates = []
    for variant in CANDIDATES:
        trial = trials[variant]
        for alpha in ALPHAS:
            row = trial['metrics'][str(alpha)]
            candidates.append(dict(variant=variant, epoch=trial['signature']['epoch'], beam=4, alpha=alpha,
                                   bleu4=row['scores']['bleu4'], cached=row.get('cache_differences') == 0,
                                   checkpoint_sha256=trial['signature']['checkpoint_sha256']))
    # max keeps the first entry on ties, following CANDIDATES and ALPHAS order.
    return dict(winner=max(candidates, key=lambda c: c['bleu4']), candidates=candidates,
                seeds=dict(bleu4=seeds, mean=statistics.mean(seeds), sample_std=statistics.stdev(seeds)),
                validation_sha256={v: digest(validation_path(key, v)) for v in trials})


def freeze():
    from audit_optimization import check_selection, check_training

    check_training()
    path = OUT / 'selection.json'
    if not path.exists():
        setup()
        if not (OUT / 'speed.json').exists():
            benchmark()
        for key in FAMILIES:
            for variant in ('base', *TRIALS):
                validate(key, variant)
        summary = {key: summarize(key) for key in FAMILIES}
        save(path, dict(split='val', count=1014, families=summary,
                        speed_sha256=digest(OUT / 'speed.json'),
                        baseline_selection_sha256=digest(RESULTS / 'selection.json')))
    check_selection()
    for family, info in read(path)['families'].items():
        print(family, info['winner'], flush=True)


def test():
    from audit_optimization import check_selection, check_test
    from evaluate import score_systems

    check_selection()
    if not (OUT / 'test.json').exists():
        setup()
        jobs = {}
        for key, info in read(OUT / 'selection.json')['families'].items():
            winner = info['winner']
            model = load_trial(key, winner['variant'])
            if winner['cached']:
                model = CachedTransformer(model)
            jobs[key] = (model, (winner['beam'], winner['alpha']))
        score_systems(jobs, OUT)
    check_test()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['validate', 'freeze', 'test'])
    parser.add_argument('--model', choices=FAMILIES)
    parser.add_argument('--variants', nargs='+', choices=('base', *TRIALS))
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze()
    elif args.action == 'test':
        test()
    else:
        if not args.model or not args.variants:
            parser.error('validate needs --model and --variants')
        if (OUT / 'selection.json').exists():
            parser.error('Selection frozen. Use a fresh directory to change the sweep.')
        setup()
        for variant in args.variants:
            validate(args.model, variant)
