"""Download revision-pinned public assets. Verify Hub Git blobs or published LFS hashes."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import requests
from config import BACKBONE, BACKBONE_REV, CACHE, DATA, DATA_REV, digest

# (size in bytes, Git blob SHA-1 or LFS SHA-256), obtained from the pinned Hub revisions.
DATA_FILES = {
    'train.jsonl': (4598515, 'f173230762dde4c8f478e9f93dddc075fa2a4bb3'),
    'val.jsonl': (163562, 'd583e2078e7eb1947c2abc8f53e0835720b54c97'),
    'test.jsonl': (156307, 'ff23cdf3e1ad4d09cada541f78cfc49410db6ebd'),
}
MODEL_FILES = {
    'config.json': (729, '6c9d2ed40c51a61de316577d0defa29b2c6c2c3b'),
    'merges.txt': (456318, '226b0752cac7789c48f0cb3ec53eda48b7be36cc'),
    'vocab.json': (898825, 'c3972d7e638fc3560500bc0bd5bd2d18291eb79e'),
    'tokenizer_config.json': (52, 'efd16ae3cb656c5ffd4d21193daf24794aafb0d7'),
    'pytorch_model.bin': (1624928186, '3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87'),
}


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(expected) == 64:
        return digest(path) == expected
    header = f'blob {size}\0'.encode()
    return hashlib.sha1(header + path.read_bytes()).hexdigest() == expected


def obtain(repo, revision, folder, files):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (size, expected) in files.items():
        target = folder / name
        if valid(target, size, expected):
            continue
        partial = target.with_suffix(target.suffix + '.partial')
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
        for attempt in range(6):
            if valid(partial, size, expected):
                break
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= size:
                offset = 0
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            try:
                with requests.get(url, params={'download': 'true', 'request': time.time_ns()},
                                  headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206 and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Server returned an unexpected byte range')
                    mode = 'ab' if offset and response.status_code == 206 else 'wb'
                    with partial.open(mode) as out:
                        for block in response.iter_content(1024 * 1024):
                            out.write(block)
                if valid(partial, size, expected):
                    break
            except (OSError, ValueError, requests.RequestException) as exc:
                print(f'{name}: retry {attempt + 1}, {type(exc).__name__}', flush=True)
            time.sleep(min(2 ** attempt, 10))
        if not valid(partial, size, expected):
            raise RuntimeError(f'Unverified or incomplete download: {name}')
        os.replace(partial, target)
        print(f'Verified {name} ({size:,} bytes)', flush=True)


def model_cache():
    hub = CACHE / 'hub'
    model = hub / ('models--' + BACKBONE.replace('/', '--'))
    obtain(BACKBONE, BACKBONE_REV, model / 'snapshots' / BACKBONE_REV, MODEL_FILES)
    (model / 'refs').mkdir(exist_ok=True)
    (model / 'refs/main').write_text(BACKBONE_REV, encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('asset', choices=['data', 'scorer'])
    args = parser.parse_args()
    if args.asset == 'scorer':
        model_cache()
    else:
        obtain('datasets/bentrevett/multi30k', DATA_REV, DATA, DATA_FILES)
