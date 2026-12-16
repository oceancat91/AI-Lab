"""Score the frozen translation systems on all 1,000 examples with one common evaluator."""
import csv
from hashlib import sha256
from importlib import metadata
import os
import time

import torch

from check_rigor import run as check
from config import BACKBONE, BACKBONE_REV, CACHE, RESULTS, digest, read, save
from data import Corpus
from fetch import model_cache
from generate import lexical, translate
from train import load_best, setup


def semantic(hypotheses, references):
    # Keep the public model ID so bert_score chooses its default tuned layer.
    model_cache()
    os.environ['HF_HUB_CACHE'] = str((CACHE / 'hub').resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from bert_score import score
    from bert_score.utils import model2layers
    start = time.perf_counter()
    (p, r, f1), signature = score(hypotheses, references, model_type=BACKBONE, lang='en',
                                  verbose=True, return_hash=True)
    info = dict(model_type=BACKBONE, revision=BACKBONE_REV, num_layers=model2layers[BACKBONE],
                signature=signature, library=metadata.version('bert-score'), lang='en',
                idf=False, rescale_with_baseline=False, use_fast_tokenizer=False,
                seconds=time.perf_counter()-start)
    assert all(torch.isfinite(tensor).all() for tensor in (p, r, f1))
    return f1.tolist(), info


def evaluate():
    check(5)
    setup()
    selection = read(RESULTS / 'selection.json')
    systems = list(dict.fromkeys(selection['base_systems'] + [f'{v["run"]}/{v["decoder"]}' for v in selection['winners'].values()]))
    jobs = {}
    for system in systems:
        key, method = system.split('/')
        jobs[system] = (load_best(key), method)
    score_systems(jobs, RESULTS)
    check(6)


def score_systems(jobs, directory):
    """Use the same references, lexical scoring and default DeBERTa call in both rounds."""
    from cached import CachedTransformer

    test = Corpus('test')
    systems = list(jobs)
    references = [target for _, target in test.pairs]
    all_rows, summary = {}, {}
    for system, (model, method) in jobs.items():
        start = time.perf_counter()
        rows = translate(model, test, method)
        seconds = time.perf_counter() - start
        timing = dict(decode_seconds=seconds)
        if isinstance(model, CachedTransformer):
            start = time.perf_counter()
            original = translate(model.model, test, method)
            original_seconds = time.perf_counter() - start
            different = sum(a != b for a, b in zip(original, rows, strict=True))
            timing.update(cache_differences=different, cached_seconds=seconds, original_seconds=original_seconds)
            if different:
                rows = original
                timing['decode_seconds'] = original_seconds
        lexical_scores, rouge = lexical([row['text'] for row in rows], references)
        all_rows[system] = [dict(index=row['index'], reference_sha256=sha256(ref.encode('utf-8')).hexdigest(),
                             prediction=row['text'], generated_subwords=len(row['tokens']), eos=int(row['eos']),
                             rougeL=r) for row, ref, r in zip(rows, references, rouge, strict=True)]
        summary[system] = dict(**lexical_scores, **timing, eos_fraction=sum(row['eos'] for row in rows)/len(rows))
        print(f'Generated {len(rows)} outputs for {system}', flush=True)
    hypotheses = [row['prediction'] for system in systems for row in all_rows[system]]
    f1s, info = semantic(hypotheses, references * len(systems))
    n = len(references)
    folder = directory / 'predictions'
    folder.mkdir(parents=True, exist_ok=True)
    for i, system in enumerate(systems):
        rows = all_rows[system]
        scores = f1s[i*n:(i+1)*n]
        for row, f1 in zip(rows, scores, strict=True):
            row['bert_f1'] = f1
        name = system.replace('/', '_')
        path = folder / f'{name}.csv'
        with path.with_suffix('.partial').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(path.with_suffix('.partial'), path)
        summary[system].update(bert_f1=sum(scores) / n, predictions_sha256=digest(path))
    save(directory / 'test.json', dict(count=n, selection_sha256=digest(directory / 'selection.json'),
         bert_score=info, systems=summary))


if __name__ == '__main__':
    if (RESULTS / 'test.json').exists():
        check(6)
    else:
        evaluate()
