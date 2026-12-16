"""Run cumulative mechanical checks for the stages defined in WORKFLOW.md."""
import argparse
import csv
import math
from pathlib import Path

from config import (BACKBONE, DATA_REV, DECODERS, EPOCHS, RESULTS, RUNS, SEED, TRAIN_SOURCES,
                    VOCAB, digest, read)

TEMPLATE = '5da4581bc9b5622b4f897f097ebab20c6095f4afdf566a754fc46560577fff9e'
HANDOUT = 'adbb70f56959f747032044dd70850a85993835cc752401ccbc24b8064bbe64c7'


def gate(stage):
    if stage == 0:
        assert all(Path(p).is_file() for p in ['README.md', 'requirements.txt', 'report.pdf'])
        # The four-item submission has no TeX or repository administration files.
        if Path('code/pack.py').is_file() or Path('WORKFLOW.md').is_file():
            assert digest('实验报告模板.tex') == TEMPLATE
            handout = Path('当代人工智能作业四.pdf')
            if handout.exists():
                assert digest(handout) == HANDOUT
            assert all(Path(p).is_file() for p in ['WORKFLOW.md', 'AGENTS.md', 'environment.yml'])
        env = read(RESULTS / 'environment.json')
        assert env['packages']['bert-score'] == '0.3.13' and env['device'] == 'cpu'
    elif stage == 1:
        data = read(RESULTS / 'data.json')
        assert (data['revision'], data['fitted_on'], data['training_pairs'], data['validation_pairs'],
                data['vocabulary']) == (DATA_REV, 'train', 29000, 1014, VOCAB)
        assert set(data['sha256']) == {'train.jsonl', 'val.jsonl', 'test.jsonl'}
    elif stage == 2:
        checks = read(RESULTS / 'invariants.json')
        assert checks['passed'] and checks['tests'] >= 7
        counts = checks['parameters']
        assert abs(counts['T0'] / counts['R0'] - 1) <= .10
    elif stage in (3, 4):
        hashes = {name: digest(Path('code') / name) for name in TRAIN_SOURCES}
        for key in (['R0'] if stage == 3 else RUNS):
            summary = read(RESULTS / 'runs' / f'{key}.json')
            protocol, rows = summary['protocol'], summary['history']
            assert (protocol['sources'], protocol['data_manifest'], protocol['seed']) == (hashes, digest(RESULTS/'data.json'), SEED)
            assert (protocol['architecture'], protocol['peak_lr']) == RUNS[key]
            assert [row['epoch'] for row in rows] == list(range(1, EPOCHS + 1))
            for row in rows:
                for split, n in [('train', 29000), ('val', 1014)]:
                    assert row[split]['examples'] == n and row[split]['seconds'] > 0
                    assert row[split]['tokens'] == read(RESULTS / 'data.json')['token_counts'][split]['en']['tokens'] + n
                    assert math.isfinite(row[split]['nll']) and row[split]['nll'] > 0
                assert row['train']['gradient_mean'] > 0
            best = min(rows, key=lambda r: (r['val']['nll'], r['epoch']))
            assert (summary['best_epoch'], summary['best_val_nll']) == (best['epoch'], best['val']['nll'])
            assert summary['parameters'] == read(RESULTS / 'invariants.json')['parameters'][key]
    elif stage == 5:
        sel = read(RESULTS / 'selection.json')
        assert sel['split'] == 'val' and sel['pairs'] == 1014 and set(sel['candidates']) == set(RUNS)
        for key, row in sel['candidates'].items():
            run = read(RESULTS/'runs'/f'{key}.json')
            assert (row['checkpoint_sha256'], row['epoch'], row['val_nll']) == (run['checkpoint_sha256'], run['best_epoch'], run['best_val_nll'])
        for family in ['R', 'T']:
            candidates = sel['candidates']
            key = min((k for k in RUNS if k.startswith(family)), key=lambda k: (-candidates[k]['metrics']['bleu4'], candidates[k]['val_nll'], k))
            method = max(DECODERS, key=lambda m: sel['decoding'][key][m]['bleu4'])
            assert sel['winners'][family] == dict(run=key, decoder=method)
    elif stage == 6:
        result = read(RESULTS / 'test.json')
        sel = read(RESULTS / 'selection.json')
        systems = set(sel['base_systems']) | {f'{x["run"]}/{x["decoder"]}' for x in sel['winners'].values()}
        assert set(result['systems']) == systems and result['selection_sha256'] == digest(RESULTS / 'selection.json')
        assert result['bert_score']['model_type'] == BACKBONE and result['count'] == 1000
        for name, row in result['systems'].items():
            path = RESULTS / 'predictions' / (name.replace('/', '_') + '.csv')
            assert digest(path) == row['predictions_sha256']
            with path.open(encoding='utf-8', newline='') as f:
                predictions = list(csv.DictReader(f))
            assert [int(p['index']) for p in predictions] == list(range(1000))
            assert all(p['reference_sha256'] and 'prediction' in p for p in predictions)
            for key in ('rougeL', 'bert_f1'):
                assert abs(sum(float(p[key]) for p in predictions) / 1000 - row[key]) < 2e-6
            assert all(0 <= row[k] <= 100 for k in ('bleu1', 'bleu2', 'bleu4'))
    elif stage == 7:
        analysis = read(RESULTS / 'analysis.json')
        assert analysis['example_index'] == 0 and len(analysis['figures']) >= 3
        assert all(digest(RESULTS/'figures'/name) == checksum for name, checksum in analysis['figures'].items())
    elif stage == 8:
        import re
        from pypdf import PdfReader
        from audit_optimization import check_analysis, check_selection, check_test
        check_selection()
        check_test()
        check_analysis()
        pdf = PdfReader('report.pdf')
        assert 1 <= len(pdf.pages) <= 8
        extracted = re.sub(r'\s+', '', ''.join(page.extract_text() for page in pdf.pages))
        systems = list(read(RESULTS / 'test.json')['systems'].values())
        systems.extend(read(RESULTS / 'optimization' / 'test.json')['systems'].values())
        for system in systems:
            values = []
            for metric in ('bleu1', 'bleu2', 'bleu4', 'rougeL', 'bert_f1'):
                number = format(system[metric], '.2f' if metric.startswith('bleu') else '.4f')
                assert number in extracted, f'Missing {metric} value {number} in compiled report'
                values.append(number)
            assert ''.join(values) in extracted, f'Missing complete score row: {values}'
        if not Path('code/pack.py').exists():
            print('Checked the delivered PDF and results. TeX source review is available in the repository.')
            return
        template = Path('实验报告模板.tex').read_bytes()
        tex = Path('report.tex').read_bytes()
        assert tex.split(rb'\begin{document}')[0] == template.split(rb'\begin{document}')[0]
        for level in (b'section', b'subsection'):
            pattern = rb'\\' + level + rb'\{([^}]+)\}'
            assert re.findall(pattern, tex) == re.findall(pattern, template)
        review = read(RESULTS / 'report_review.json')
        assert review['pdf_sha256'] == digest('report.pdf')
        assert review['pages_reviewed'] == list(range(1, len(pdf.pages) + 1))
        assert all(digest(name) == expected for name, expected in review['sources_sha256'].items())


def run(stage):
    for current in range(stage + 1):
        gate(current)
    print(f'Stages 0-{stage} passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, type=int, choices=range(9))
    run(parser.parse_args().stage)
