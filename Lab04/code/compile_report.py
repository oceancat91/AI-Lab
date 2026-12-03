"""Compile the supplied ctexart layout with Tectonic/XeTeX and its own TeX Gyre fonts."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET


def compile_pdf(source, outdir):
    fonts = Path('cache/tex-fonts')
    fonts.mkdir(parents=True, exist_ok=True)
    for style in ['regular', 'bold', 'italic', 'bolditalic']:
        name = f'texgyretermes-{style}.otf'
        dest = fonts / name
        if not dest.is_file():
            result = subprocess.run(['tectonic', '-X', 'bundle', 'cat', name],
                                    stdout=subprocess.PIPE, check=True)
            if not result.stdout.startswith(b'OTTO'):
                raise ValueError(f'Unexpected font data: {name}')
            dest.write_bytes(result.stdout)
    # Some Windows fontconfig builds cannot scan a directory with a non-ASCII name.
    with TemporaryDirectory(prefix='lab4-tex-fonts-') as temporary:
        fontdir = Path(temporary)
        for otf in fonts.glob('*.otf'):
            shutil.copyfile(otf, fontdir / otf.name)
        cfg = ET.Element('fontconfig')
        ET.SubElement(cfg, 'dir').text = fontdir.as_posix()
        ET.SubElement(cfg, 'cachedir').text = (fontdir / 'fc-cache').as_posix()
        config = fontdir / 'fonts.conf'
        ET.ElementTree(cfg).write(config, encoding='utf-8', xml_declaration=True)
        env = dict(os.environ, FONTCONFIG_FILE=str(config), FONTCONFIG_PATH=str(fontdir))
        outdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(['tectonic', '-X', 'compile', '--keep-logs', '--outdir', str(outdir), str(source)],
                       env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('report.tex'))
    parser.add_argument('--outdir', type=Path, default=Path('tmp/tex'))
    args = parser.parse_args()
    compile_pdf(args.source, args.outdir)
