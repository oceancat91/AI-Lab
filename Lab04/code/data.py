"""Original Multi30k splits, training-only subwords and deterministic length buckets."""
import io
import json
import random

import sentencepiece as spm
import torch

from config import BATCH, BOS, CACHE, DATA, DATA_REV, EOS, PAD, RESULTS, SEED, TOKENIZER, UNK, VOCAB, digest, read, save
from fetch import DATA_FILES, obtain, valid

COUNTS = {'train': 29000, 'val': 1014, 'test': 1000}


def raw_pairs(split):
    if split == 'test' and not (RESULTS / 'selection.json').is_file():
        raise RuntimeError('Freeze validation selection before opening the test split')
    path = DATA / f'{split}.jsonl'
    if not valid(path, *DATA_FILES[path.name]):
        raise ValueError(f'{split} file fails the published Git blob fingerprint')
    pairs = []
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ('de', 'en')):
            raise ValueError('Invalid translation pair')
        pairs.append((row['de'], row['en']))
    if len(pairs) != COUNTS[split]:
        raise ValueError(f'Incorrect {split} cardinality')
    return pairs


def processor():
    return spm.SentencePieceProcessor(model_file=str(TOKENIZER))


def prepare():
    obtain('datasets/bentrevett/multi30k', DATA_REV, DATA, DATA_FILES)
    train, validation = raw_pairs('train'), raw_pairs('val')
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=(sentence for pair in train for sentence in pair), model_writer=buffer,
        model_type='bpe', vocab_size=VOCAB, pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=UNK,
        character_coverage=1., shuffle_input_sentence=False, num_threads=1, minloglevel=1)
    TOKENIZER.write_bytes(buffer.getvalue())
    sp = processor()
    summaries = {}
    for split, pairs in [('train', train), ('val', validation)]:
        summaries[split] = {}
        for side, sentences in zip(('de', 'en'), zip(*pairs)):
            tokens = sp.encode(list(sentences))
            count = sum(len(row) for row in tokens)
            summaries[split][side] = dict(tokens=count, unknown=sum(row.count(UNK) for row in tokens),
                                          max_length=max(map(len, tokens)))
    save(RESULTS / 'data.json', dict(dataset='bentrevett/multi30k', revision=DATA_REV,
         direction='de-en', fitted_on='train', training_pairs=len(train), validation_pairs=len(validation),
         vocabulary=sp.get_piece_size(), tokenizer_sha256=digest(TOKENIZER), token_counts=summaries,
         sha256={name: digest(DATA / name) for name in DATA_FILES}))


class Corpus:
    def __init__(self, split):
        self.pairs = raw_pairs(split)
        self.sp = processor()
        sources, targets = zip(*self.pairs)
        rows = [self.sp.encode(list(side), add_bos=True, add_eos=True) for side in (sources, targets)]
        self.src_len, self.tgt_len = [torch.tensor(list(map(len, side))) for side in rows]
        self.src, self.tgt = [torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in side],
                                                               batch_first=True, padding_value=PAD) for side in rows]
        self.lengths = torch.maximum(self.src_len, self.tgt_len).tolist()

    def batches(self, epoch=None, size=BATCH):
        ids = list(range(len(self.pairs)))
        if epoch is None:
            groups = [ids[i:i + size] for i in range(0, len(ids), size)]
        else:
            rng = random.Random(SEED + epoch)
            rng.shuffle(ids)
            groups = []
            for i in range(0, len(ids), size * 16):
                bucket = sorted(ids[i:i + size * 16], key=self.lengths.__getitem__)
                groups.extend(bucket[j:j + size] for j in range(0, len(bucket), size))
            rng.shuffle(groups)
        for group in groups:
            idx = torch.tensor(group)
            yield (group, self.src[:, :int(self.src_len[idx].max())].index_select(0, idx),
                   self.tgt[:, :int(self.tgt_len[idx].max())].index_select(0, idx))


if __name__ == '__main__':
    prepare()
