"""Portable integrity checks for second-round records. No access to held-out references."""
import argparse
import csv
import math
from pathlib import Path
import statistics

from config import (BACKBONE, BATCH, DIM, EPOCHS, RESULTS, RUNS, SEED, THREADS, TRAIN_SOURCES,
                    VOCAB, digest, read)
from experiments import (CANDIDATES, EXTENSIONS, FAMILIES, LARGE_VOCAB, LIMIT, OUT, PATIENCE,
                         REPLICATES, SMOOTHING, TRIALS, run_path)
from optimize import ALPHAS, CONTROL, summarize, validation_path


def check_run(key, variant):
    record = read(run_path(key, variant))
    spec, rows = record['protocol'], record['history']
    original = read(RESULTS / 'runs' / f'{key}.json')
    alternate = variant == 'bpe'
    path = OUT / 'bpe' / 'data.json' if alternate else RESULTS / 'data.json'
    manifest = read(path)
    assert manifest['fitted_on'] == 'train' and manifest['sha256'] == read(RESULTS / 'data.json')['sha256']
    assert spec['model'] == key and spec['variant'] == variant
    assert spec['seed'] == REPLICATES.get(variant, SEED) and spec['order_seed'] == SEED
    assert spec['batch'] == BATCH and spec['threads'] == THREADS and spec['peak'] == RUNS[key][1]
    assert spec['sources'] == {p: digest(Path('code') / p) for p in TRAIN_SOURCES}
    assert spec['training_code'] == digest('code/experiments.py')
    assert spec['data_manifest'] == digest(path) and spec['tokenizer'] == manifest['tokenizer_sha256']
    assert spec['vocabulary'] == manifest['vocabulary'] == (LARGE_VOCAB if alternate else VOCAB)
    assert spec['smoothing'] == (SMOOTHING if variant == 'smooth' else 0.)
    assert record['parameters'] == original['parameters'] + (spec['vocabulary']-VOCAB) * (2 * DIM + 1)
    assert [r['epoch'] for r in rows] == list(range(1, len(rows)+1))
    if variant in EXTENSIONS:
        assert spec['starting_checkpoint'] == original['checkpoint_sha256']
        assert rows[:EPOCHS] == original['history'] and EPOCHS < len(rows) <= LIMIT
        assert spec['start_epoch'] == EPOCHS and spec['max_epoch'] == LIMIT and spec['patience'] == PATIENCE
        assert record['stopped_early'] == (len(rows) < LIMIT)
        for i in range(EPOCHS + 1, len(rows) + 1):
            current_best = min(rows[:i], key=lambda row: row['val']['nll'])['epoch']
            if i < len(rows):
                assert i - current_best < PATIENCE
            elif i < LIMIT:
                assert i - current_best == PATIENCE
    else:
        assert spec['start_epoch'] == 0 and spec['max_epoch'] == len(rows) == EPOCHS
        assert spec['starting_checkpoint'] is None and spec['patience'] is None
    for row in rows:
        for split, count in (('train', 29000), ('val', 1014)):
            stats = row[split]
            assert stats['examples'] == count and stats['seconds'] > 0
            assert stats['tokens'] == manifest['token_counts'][split]['en']['tokens'] + count
            assert math.isfinite(stats['nll']) and stats['nll'] > 0
        assert row['train']['gradient_mean'] > 0
        if variant == 'smooth' and row['epoch'] > EPOCHS:
            assert math.isfinite(row['train']['objective']) and row['train']['objective'] > 0
    best = min(rows, key=lambda row: row['val']['nll'])
    assert (record['best_epoch'], record['best_val_nll']) == (best['epoch'], best['val']['nll'])
    assert sum(r['train']['seconds'] for r in rows[spec['start_epoch']:]) == record['extra_train_seconds']


def check_training():
    for key in FAMILIES:
        for variant in TRIALS:
            check_run(key, variant)


def check_selection():
    check_training()
    selection = read(OUT / 'selection.json')
    assert selection['split'] == 'val' and selection['count'] == 1014
    assert selection['baseline_selection_sha256'] == digest(RESULTS / 'selection.json')
    assert selection['speed_sha256'] == digest(OUT / 'speed.json')
    speed = read(OUT / 'speed.json')
    assert (speed['epoch'], speed['split'], speed['beam'], speed['alpha']) == (8, 'val', 4, .6)
    assert speed['checkpoint_sha256'] == read(RESULTS / 'runs/T0.json')['checkpoint_sha256']
    assert [r['method'] for r in speed['trials']] == ['original', 'cached', 'cached', 'original']
    assert max(speed['max_logit_error'], speed['parent_logit_error']) < 1e-4
    times = {method: statistics.mean(r['seconds'] for r in speed['trials'] if r['method'] == method)
             for method in ('original', 'cached')}
    assert speed['mean_seconds'] == times and speed['speedup'] == times['original']/times['cached']
    for key in FAMILIES:
        for variant in ('base', *TRIALS):
            trial = read(validation_path(key, variant))
            signature = trial['signature']
            run = RESULTS / 'runs' / f'{key}.json' if variant == 'base' else run_path(key, variant)
            record = read(run)
            assert (signature['key'], signature['variant'], signature['split']) == (key, variant, 'val')
            assert signature['epoch'] == record['best_epoch'] and signature['run_sha256'] == digest(run)
            assert signature['checkpoint_sha256'] == record['checkpoint_sha256']
            assert all(digest(Path('code') / p) == sha for p, sha in signature['sources'].items())
            methods = {'greedy'} if variant in CONTROL else set()
            if variant in CANDIDATES:
                methods.update(str(alpha) for alpha in ALPHAS)
            assert set(trial['metrics']) == methods
            for method, measurement in trial['metrics'].items():
                assert measurement['examples'] == 1014 and 0 <= measurement['scores']['bleu4'] <= 100
                if key == 'T0' and method != 'greedy':
                    same = measurement['cached_sha256'] == measurement['output_sha256']
                    assert same == (measurement['cache_differences'] == 0)
                if variant == 'base' and method != '1.0':
                    label = 'greedy' if method == 'greedy' else 'beam4_lp'
                    before = read(RESULTS / 'selection.json')['decoding'][key][label]
                    assert all(abs(measurement['scores'][k] - v) < 1e-7 for k,v in before.items())
        assert selection['families'][key] == summarize(key)
    base = read(validation_path('T0', 'base'))['metrics']['0.6']
    for row in speed['trials']:
        assert row['examples'] == 1014 and row['seconds'] > 0
        field = 'cached_sha256' if row['method'] == 'cached' else 'output_sha256'
        assert row['output_sha256'] == base[field]
        assert row['different'] == (base['cache_differences'] if row['method'] == 'cached' else 0)


def check_test():
    tested = read(OUT / 'test.json')
    assert tested['selection_sha256'] == digest(OUT / 'selection.json')
    assert tested['count'] == 1000 and set(tested['systems']) == set(FAMILIES)
    previous = read(RESULTS / 'test.json')['bert_score']
    assert tested['bert_score']['model_type'] == BACKBONE
    for field in ('revision', 'num_layers', 'lang', 'idf', 'rescale_with_baseline', 'use_fast_tokenizer', 'signature'):
        assert tested['bert_score'][field] == previous[field]
    for key, summary in tested['systems'].items():
        path = OUT / 'predictions' / f'{key}.csv'
        assert summary['predictions_sha256'] == digest(path)
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        with (RESULTS / 'predictions' / f'{key}_beam4_lp.csv').open(encoding='utf-8', newline='') as f:
            old = list(csv.DictReader(f))
        assert [int(r['index']) for r in rows] == list(range(1000))
        assert [r['reference_sha256'] for r in rows] == [r['reference_sha256'] for r in old]
        for field in ('rougeL', 'bert_f1'):
            assert abs(statistics.mean(float(r[field]) for r in rows) - summary[field]) < 1e-7
        assert all(0 <= summary[metric] <= 100 for metric in ('bleu1','bleu2','bleu4'))


def check_analysis():
    report = read(OUT / 'analysis.json')
    assert report['test_sha256'] == digest(OUT / 'test.json')
    assert report['baseline_sha256'] == digest(RESULTS / 'test.json')
    assert report['figure_sha256'] == digest(OUT / 'learning.pdf')
    assert report['resamples'] == 2000 and report['seed'] == SEED
    for key in FAMILIES:
        info = report['families'][key]
        assert [d['count'] for d in info['length_bins'].values()] == [528,364,108]
        assert [e['index'] for e in info['examples']] == [0,418,657]
        original = read(RESULTS / 'test.json')['systems'][f'{key}/beam4_lp']
        current = read(OUT / 'test.json')['systems'][key]
        for metric, change in info['changes'].items():
            assert abs(current[metric] - original[metric] - change['delta']) < 1e-7
            assert change['low95'] <= change['high95']


def audit(stage):
    from check_rigor import run
    run(min(stage, 7))
    if stage >= 5:
        check_selection()
    else:
        check_training()
    if stage >= 6:
        check_test()
    if stage >= 7:
        check_analysis()
    print(f'Optimization through stage {stage} passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=range(4, 8), type=int, default=7)
    audit(parser.parse_args().stage)
