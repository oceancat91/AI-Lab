"""Fixed experiment design. Run the commands from the Lab04 directory."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

CACHE = Path('cache')
RESULTS = Path('results')
DATA = CACHE / 'data'
TOKENIZER = CACHE / 'tokenizer.model'
WEIGHTS = CACHE / 'checkpoints'
SEED, THREADS, EPOCHS, BATCH = 42, 4, 8, 128
PAD, BOS, EOS, UNK = range(4)
VOCAB, DIM, HIDDEN, HEADS, FF, DEPTH = 1536, 64, 128, 4, 128, 2
DROPOUT, MAX_OUTPUT = 0.1, 64
DATA_REV = '4589883f3d09d4ef6361784e03f0ead219836469'
BACKBONE = 'microsoft/deberta-large-mnli'
BACKBONE_REV = '7296194b9009373def4f7c5dad292651e4b5cf4e'
RUNS = {
    'R0': ('fixed', .002), 'R1': ('attention', .002), 'R2': ('bidirectional', .002),
    'R1L': ('attention', .001), 'T0': ('post', .002), 'T1': ('pre', .002),
    'T0L': ('post', .001),
}
DECODERS = {'greedy': (1, 0.), 'beam4': (4, 0.), 'beam4_lp': (4, .6)}
TRAIN_SOURCES = ('config.py', 'data.py', 'models.py', 'train.py')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', newline='\n', delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        tmp = f.name
    os.replace(tmp, path)
