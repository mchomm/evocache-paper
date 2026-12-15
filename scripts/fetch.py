"""Fetch the pinned model and the source files needed by one backend."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

from benchmark_utils import file_hash

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / 'config' / name).read_text())


def download(asset, url):
    path = ROOT / asset['destination']
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.part')
        print(f'Downloading {path.name}', flush=True)
        with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as handle:
            shutil.copyfileobj(response, handle, length=2**20)
        if file_hash(temp) != asset['sha256']:
            raise ValueError(f'Checksum failed for {temp}')
        temp.replace(path)
    elif file_hash(path) != asset['sha256']:
        raise ValueError(f'Existing file differs from the pinned version at {path}')
    print(f'Verified {asset["destination"]}')


def checkout(name, source):
    path = ROOT / 'external' / name

    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()

    if not path.exists():
        path.mkdir(parents=True)
        git('init', '-q')
    if not (path / '.git').is_dir() or git('status', '--porcelain'):
        raise ValueError(f'Expected a clean Git checkout at {path}')
    if not git('rev-list', '--all', '--max-count=1'):
        git('fetch', '--depth=1', source['url'], source['commit'])
        git('checkout', '--detach', 'FETCH_HEAD')
    if git('rev-parse', 'HEAD') != source['commit']:
        raise ValueError(f'Unexpected revision at {path}')
    print(f'Verified {name} at {source["commit"][:12]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['host', 'flash', 'nvidia'])
    parser.add_argument('--skip-weights', action='store_true')
    args = parser.parse_args()
    assets = read('assets.json')
    sources = read('sources.lock.json')
    if args.backend == 'host':
        checkout('EvSpark', sources['EvSpark'])
        for file in assets['downloads']:
            download(file, file['url'])
    elif args.backend == 'flash':
        checkout('evo2_flash', read('flash/runtime.json')['source'])
    else:
        checkout('bionemo-recipes', sources['bionemo-recipes'])
    if not args.skip_weights:
        model = assets['model']
        download(model, 'https://huggingface.co/{repo_id}/resolve/{revision}/{filename}'.format(**model))


if __name__ == '__main__':
    main()
