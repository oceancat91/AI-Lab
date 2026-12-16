"""Recalculate the published metrics from predictions and the original test references."""
import argparse
import csv
from hashlib import sha256

from config import DATA, DATA_REV, RESULTS, read
from data import raw_pairs
from fetch import DATA_FILES, obtain
from generate import lexical


def verify_round(directory, refs, with_bert):
    reference_hashes = [sha256(r.encode('utf-8')).hexdigest() for r in refs]
    systems = read(directory / 'test.json')['systems']
    candidates, stored_f1s = [], []
    for key, expected in systems.items():
        path = directory / 'predictions' / (key.replace('/', '_') + '.csv')
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert [int(r['index']) for r in rows] == list(range(len(refs)))
        assert [r['reference_sha256'] for r in rows] == reference_hashes
        hyps = [r['prediction'] for r in rows]
        actual, rouge = lexical(hyps, refs)
        assert all(abs(value - expected[name]) < 1e-6 for name, value in actual.items())
        assert all(abs(value - float(r['rougeL'])) < 1e-7 for value, r in zip(rouge, rows))
        f1 = [float(r['bert_f1']) for r in rows]
        assert abs(sum(f1)/len(f1) - expected['bert_f1']) < 1e-7
        print(key, 'matched all references, lexical metrics and recorded mean BERTScore', flush=True)
        candidates.extend(hyps)
        stored_f1s.extend(f1)
    if with_bert:
        from evaluate import semantic
        from train import setup
        setup()
        f1, _ = semantic(candidates, refs * len(systems))
        error = max(abs(a-b) for a,b in zip(f1, stored_f1s, strict=True))
        assert error < 2e-5, error
        print(f'Independent BERTScore replay: maximum F1 deviation {error:.8f}', flush=True)


def verify(with_bert):
    obtain('datasets/bentrevett/multi30k', DATA_REV, DATA, DATA_FILES)
    refs = [target for _, target in raw_pairs('test')]
    verify_round(RESULTS, refs, with_bert)
    if (RESULTS / 'optimization' / 'test.json').exists():
        verify_round(RESULTS / 'optimization', refs, with_bert)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--semantic', action='store_true')
    verify(parser.parse_args().semantic)
