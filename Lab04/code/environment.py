"""Record portable runtime facts needed to reproduce the CPU experiment."""
from importlib import metadata
import platform
import subprocess

import torch
from config import RESULTS, THREADS, save

if __name__ == '__main__':
    cpu = platform.processor()
    if platform.system() == 'Windows':
        query = '(Get-CimInstance Win32_Processor).Name'
        result = subprocess.run(['powershell', '-NoProfile', '-Command', query], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            cpu = result.stdout.strip()
    packages = ['torch', 'numpy', 'sentencepiece', 'sacrebleu', 'transformers', 'huggingface-hub',
                'bert-score', 'matplotlib', 'requests', 'pypdf']
    versions = {name: metadata.version(name) for name in packages}
    save(RESULTS / 'environment.json', dict(platform=platform.platform(), cpu=cpu, python=platform.python_version(),
         device='cpu', threads=THREADS, cuda_available=torch.cuda.is_available(), packages=versions))
    print(cpu, versions, flush=True)
