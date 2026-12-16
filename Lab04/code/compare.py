"""Paired comparisons against both published systems and the registered validation curves."""
import csv
from hashlib import sha256

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from audit_optimization import audit
from config import EPOCHS, RESULTS, SEED, digest, read, save
from data import raw_pairs
from experiments import EXTENSIONS, FAMILIES, OUT, run_path
from generate import bleu, lexical
from optimize import repeated_fourgram

DRAWS = 2000


def plot_learning():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'long': '#164D7F', 'smooth': '#B04712'}
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 2.35))
    for ax, key, title in zip(axes, FAMILIES, ['GRU + attention', 'Transformer']):
        ax.grid(axis='y', color='#DEE4EA', lw=.6)
        ax.set_axisbelow(True)
        for variant in EXTENSIONS:
            record = read(run_path(key, variant))
            rows = record['history'][EPOCHS-1:]
            epochs = [r['epoch'] for r in rows]
            for split, style in [('train', '-'), ('val', '--')]:
                ax.plot(epochs, [r[split]['nll'] for r in rows], style, lw=1.45, color=colors[variant])
            ax.scatter(record['best_epoch'], record['best_val_nll'], color=colors[variant], s=18, zorder=4)
        ax.set(title=title, xticks=range(8, 21, 2), xlim=(7.8, 20.35), xlabel='Epoch')
    axes[0].set_ylabel('Hard-label NLL')
    handles = [Line2D([], [], lw=1.8, color=colors['long'], label='Cross-entropy'),
               Line2D([], [], lw=1.8, color=colors['smooth'], label='Label smoothing'),
               Line2D([], [], color='#3A4147', lw=1.3, label='Train'),
               Line2D([], [], color='#3A4147', lw=1.3, ls='--', label='Validation'),
               Line2D([], [], color='#3A4147', ls='', marker='o', ms=4, label='Best validation')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.09), ncol=5, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.07, right=.985, bottom=.20, top=.82, wspace=.22)
    fig.savefig(OUT / 'learning.pdf', bbox_inches='tight', pad_inches=.04,
                metadata={'Creator':'Lab04', 'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def checked_predictions(directory, name, references):
    summary = read(directory / 'test.json')['systems'][name]
    path = directory / 'predictions' / (name.replace('/', '_') + '.csv')
    assert digest(path) == summary['predictions_sha256']
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['index']) for row in rows] == list(range(len(references)))
    assert [r['reference_sha256'] for r in rows] == [sha256(ref.encode()).hexdigest() for ref in references]
    outputs = [r['prediction'] for r in rows]
    scores, rouge = lexical(outputs, references)
    assert all(abs(value - summary[k]) < 1e-7 for k, value in scores.items())
    np.testing.assert_allclose(rouge, [float(r['rougeL']) for r in rows], atol=1e-8)
    f1 = np.array([float(r['bert_f1']) for r in rows])
    assert abs(f1.mean() - summary['bert_f1']) < 1e-7
    # The pinned SacreBLEU exposes sufficient counts per reference pair. Resample
    # these counts and recompute corpus BLEU, including its brevity penalty.
    metric = bleu(4)
    stats = np.array(metric._extract_corpus_statistics(outputs, [references]), dtype=np.int64)
    assert abs(corpus_bleu(stats) - scores['bleu4']) < 1e-7
    return dict(outputs=outputs, stats=stats, rougeL=np.array(rouge), bert_f1=f1)


def corpus_bleu(stats):
    return bleu(4)._compute_score_from_stats(stats.sum(axis=0).tolist()).score


def paired_changes(before, after):
    rng = np.random.default_rng(SEED)
    n = len(before['outputs'])
    delta = {metric: after[metric] - before[metric] for metric in ('rougeL','bert_f1')}
    changes = dict(bleu4=corpus_bleu(after['stats']) - corpus_bleu(before['stats']),
                   **{k: float(v.mean()) for k, v in delta.items()})
    draws = []
    for _ in range(DRAWS):
        indices = rng.integers(n, size=n)
        gap = corpus_bleu(after['stats'][indices]) - corpus_bleu(before['stats'][indices])
        draws.append([gap, delta['rougeL'][indices].mean(), delta['bert_f1'][indices].mean()])
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return {k: dict(delta=value, low95=float(lo[i]), high95=float(hi[i]))
            for i, (k, value) in enumerate(changes.items())}


def length_bins(pairs, outputs):
    bins = {}
    lengths = np.array([len(source.split()) for source, _ in pairs])
    for label, low, high in [('1-10',1,10), ('11-15',11,15), ('16+',16,np.inf)]:
        mask = (lengths >= low) & (lengths <= high)
        bins[label] = dict(count=int(mask.sum()), bleu4=corpus_bleu(outputs['stats'][mask]),
                           rougeL=float(outputs['rougeL'][mask].mean()),
                           bert_f1=float(outputs['bert_f1'][mask].mean()))
    return bins


def analyze():
    audit(6)
    pairs = raw_pairs('test')
    refs = [ref for _, ref in pairs]
    families, current = {}, {}
    for key in FAMILIES:
        old = checked_predictions(RESULTS, f'{key}/beam4_lp', refs)
        new = checked_predictions(OUT, key, refs)
        current[key] = new
        examples = [dict(index=i, source=pairs[i][0], reference=refs[i],
                         before=old['outputs'][i], after=new['outputs'][i]) for i in (0, 418, 657)]
        repeated = {label: sum(repeated_fourgram(bleu(4).tokenizer(s).split()) for s in record['outputs'])
                    for label, record in [('before', old), ('after', new)]}
        families[key] = dict(changes=paired_changes(old, new), length_bins=length_bins(pairs, new),
                             examples=examples, repeated_sentences=repeated)
        print(key, families[key]['changes'], flush=True)
    plot_learning()
    save(OUT / 'analysis.json', dict(families=families, seed=SEED, resamples=DRAWS,
         test_sha256=digest(OUT / 'test.json'), baseline_sha256=digest(RESULTS / 'test.json'),
         optimized_T0_minus_R1=paired_changes(current['R1'], current['T0']),
         figure_sha256=digest(OUT / 'learning.pdf')))
    audit(7)


if __name__ == '__main__':
    analyze()
