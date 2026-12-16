"""Produce the local course-format archive from the verified deliverables."""
import argparse
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from check_rigor import run as check


def pack(target):
    check(8)
    files = [Path(name) for name in ('README.md', 'requirements.txt', 'report.pdf')]
    tools = {'pack.py', 'compile_report.py'}
    files += sorted(p for p in Path('code').glob('*.py') if p.name not in tools)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.partial')
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, path.as_posix())
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {p.as_posix() for p in files}
        assert {p.split('/')[0] for p in archive.namelist()} == {'code', 'README.md', 'requirements.txt', 'report.pdf'}
        for path in files:
            assert archive.read(path.as_posix()) == path.read_bytes()
    os.replace(tmp, target)
    print(f'{target}: verified {len(files)} entries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    pack(parser.parse_args().output)
