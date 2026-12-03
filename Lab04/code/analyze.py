"""Turn actual training curves, fixed test translations and attention tensors into report figures."""
import csv
from hashlib import sha256

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from check_rigor import run as check
from config import BOS, EOS, MAX_OUTPUT, PAD, RESULTS, RUNS, SEED, digest, read, save
from data import Corpus
from generate import lexical
from train import load_best, setup

FIGURES = RESULTS / 'figures'
COLORS = {'R0':'#253b52', 'R1':'#0a8279', 'R2':'#b65d22', 'R1L':'#795397',
          'T0':'#245591', 'T1':'#bd5b2d', 'T0L':'#00877d'}


def save_figure(fig, name):
    fig.savefig(FIGURES / (name + '.pdf'), bbox_inches='tight', pad_inches=.055,
                metadata={'Creator':'Lab04', 'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def training_figures(runs, selection):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.65), sharey=True, layout='constrained')
    for ax, family, title in zip(axes, ('R', 'T'), ('GRU models', 'Transformer models')):
        for key, summary in runs.items():
            if not key.startswith(family):
                continue
            history = summary['history']
            x = [r['epoch'] for r in history]
            ax.plot(x, [r['train']['nll'] for r in history], color=COLORS[key], lw=1.3, label=key)
            ax.plot(x, [r['val']['nll'] for r in history], '--', color=COLORS[key], lw=1.2)
        ax.set(title=title, xlabel='Epoch', xticks=x)
        ax.legend(ncol=2, loc='upper right')
    axes[0].set_ylabel('Target-token NLL')
    save_figure(fig, 'loss')

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 2.55), layout='constrained')
    for key in [k for k in RUNS if k.startswith('R')]:
        h = runs[key]['history']
        a.plot([r['epoch'] for r in h], [r['train']['gradient_p95'] for r in h],
               color=COLORS[key], marker='.', label=key)
    a.axhline(1., ls=':', color='#4e5457', lw=1)
    a.set(title='GRU gradient norms before clipping', xlabel='Epoch', ylabel='95th percentile', xticks=x)
    a.legend(ncol=2)
    names = ['greedy','beam4','beam4_lp']
    data = selection['decoding']
    for key, mark in zip(data, ['o','s']):
        b.plot(range(3), [data[key][method]['bleu4'] for method in names], marker=mark,
               color=COLORS[key], label=key)
    b.set(title='Validation decoding comparison', xticks=range(3), xticklabels=['Greedy','Beam 4','Beam 4 + LP'],
          ylabel='Corpus BLEU-4')
    b.legend()
    save_figure(fig, 'gradient_decoding')


def word_groups(sp, ids):
    labels, groups = [], []
    for i, piece_id in enumerate(ids):
        if piece_id in (PAD, BOS, EOS):
            continue
        piece = sp.id_to_piece(piece_id)
        if piece.startswith('▁') or not groups:
            labels.append(piece.lstrip('▁'))
            groups.append([i])
        else:
            labels[-1] += piece
            groups[-1].append(i)
    return labels, groups


@torch.inference_mode()
def attention_figure(test):
    src = test.src[:1, :int(test.src_len[0])]
    tgt = test.tgt[:1, :int(test.tgt_len[0])]
    src_words, src_groups = word_groups(test.sp, src[0].tolist())
    tgt_words, tgt_groups = word_groups(test.sp, tgt[0, 1:].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(9.4, max(3.05, .23*len(tgt_words)+1.25)),
                             sharey=True, layout='constrained')
    matrices = {}
    for ax, key, title in zip(axes, ('R1','T0'), ('R1 · Luong attention','T0 · final cross-attention')):
        model = load_best(key)
        _, _, weights = model.decode(tgt[:, :-1], model.encode(src))
        weights = weights[0].numpy()
        matrix = np.array([[weights[np.ix_(tg, sg)].sum(axis=1).mean() for sg in src_groups] for tg in tgt_groups])
        matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1e-12)
        matrices[key] = matrix.tolist()
        im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        ax.set(title=title, xticks=range(len(src_words)), yticks=range(len(tgt_words)))
        ax.set_xticklabels(src_words, rotation=45, ha='right', rotation_mode='anchor', fontsize=8)
        ax.set_yticklabels(tgt_words, fontsize=8)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=.68, label='Attention mass')
    save_figure(fig, 'attention')
    return dict(source_words=src_words, target_words=tgt_words, matrices=matrices)


@torch.inference_mode()
def generation_figure(test):
    src = test.src[:1, :int(test.src_len[0])]
    traces = {}
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.55), layout='constrained')
    for ax, key in zip(axes, ('R0', 'T0')):
        model = load_best(key)
        enc = model.encode(src)
        prefix = torch.tensor([[BOS]])
        state, trace = None, []
        for step in range(MAX_OUTPUT):
            logits, state, _ = model.step(prefix, enc, state)
            probs = logits[0].softmax(-1)
            probs[[PAD, BOS]] = 0
            top = probs.topk(2)
            ids = top.indices.tolist()
            trace.append(dict(step=step+1, token=ids[0], chosen=test.sp.id_to_piece(ids[0]),
                              p=float(top.values[0]), alternative=test.sp.id_to_piece(ids[1]), p2=float(top.values[1])))
            if ids[0] == EOS:
                break
            prefix = torch.cat((prefix, top.indices[:1].view(1, 1)), 1)
        traces[key] = trace
        x = np.arange(1, len(trace) + 1)
        ax.plot(x, [t['p'] for t in trace], 'o-', ms=3.2, lw=1.25, color=COLORS[key], label='Chosen')
        ax.plot(x, [t['p2'] for t in trace], '.--', ms=3, lw=1, color='#a35333', label='Runner-up')
        ax.set(ylim=(-.03,1.04), xticks=x, ylabel=f'{key}  P(token)')
        ax.set_xticklabels([t['chosen'].replace('▁','·') for t in trace], rotation=36,
                           ha='right', rotation_mode='anchor', fontsize=8)
        ax.legend(loc='center left', bbox_to_anchor=(1.005, .5), fontsize=7)
    save_figure(fig, 'generation')
    return traces


def analyze():
    check(6)
    setup()
    FIGURES.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10,
                         'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':True,
                         'grid.alpha':.18, 'axes.axisbelow':True, 'legend.fontsize':8,
                         'legend.frameon':False, 'pdf.fonttype':42})
    runs = {k: read(RESULTS/'runs'/f'{k}.json') for k in RUNS}
    selection = read(RESULTS/'selection.json')
    test_result = read(RESULTS/'test.json')
    test = Corpus('test')
    training_figures(runs, selection)
    attention, trace = attention_figure(test), generation_figure(test)
    refs = [p[1] for p in test.pairs]
    tables, strata = {}, {}
    winners = [f'{v["run"]}/{v["decoder"]}' for v in selection['winners'].values()]
    for sys, expected in test_result['systems'].items():
        path = RESULTS/'predictions'/(sys.replace('/','_') + '.csv')
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert [row['reference_sha256'] for row in rows] == [sha256(s.encode('utf-8')).hexdigest() for s in refs]
        hyps = [r['prediction'] for r in rows]
        scores, _ = lexical(hyps, refs)
        for name, value in scores.items():
            assert abs(value - expected[name]) < 1e-6
        tables[sys] = rows
        strata[sys] = {}
        for label, low, high in [('1-10', 1, 10), ('11-15', 11, 15), ('16+', 16, 10000)]:
            ids = [i for i,(src, _) in enumerate(test.pairs) if low <= len(src.split()) <= high]
            values, _ = lexical([hyps[i] for i in ids], [refs[i] for i in ids])
            strata[sys][label] = dict(count=len(ids), **values)
    for key, steps in trace.items():
        decoded = test.sp.decode([s['token'] for s in steps if s['token'] != EOS])
        assert decoded == tables[key + '/greedy'][0]['prediction']
    r, t = (tables[name] for name in winners)
    delta = np.array([float(b['rougeL']) - float(a['rougeL']) for a,b in zip(r,t)])
    rng = np.random.default_rng(SEED)
    bootstrap = np.array([delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(2000)])
    examples = []
    for reason,i in [('first',0),('largest_T_minus_R',int(np.argmax(delta))),('smallest_T_minus_R',int(np.argmin(delta)))]:
        examples.append(dict(rule=reason,index=i,source=test.pairs[i][0],reference=refs[i],
                        translations={sys:rows[i]['prediction'] for sys,rows in tables.items()}))
    save(RESULTS/'analysis.json', dict(example_index=0, attention=attention, generation=trace,
         length_bins=strata, examples=examples, paired_rougeL=dict(contrast=winners[::-1], point=float(delta.mean()),
         interval95=np.quantile(bootstrap,[.025,.975]).tolist(), resamples=2000, seed=SEED),
         figures={p.name:digest(p) for p in sorted(FIGURES.glob('*.pdf'))}))
    check(7)


if __name__ == '__main__':
    analyze()
