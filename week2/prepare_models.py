"""Download pinned public model files once; runtime inference remains local."""
from __future__ import annotations

import hashlib
import json
import time

from week2.common import MODELS, utc_now, write_json


def download(repo, revision, filename, directory, expected_sha256=None):
    import requests
    destination = directory / filename
    temporary = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(3):
        try:
            with requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{filename}',
                              stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                expected = int(response.headers.get('Content-Length', 0))
                size, sha, last_report = 0, hashlib.sha256(), 0
                with temporary.open('wb') as handle:
                    for block in response.iter_content(1024 * 1024):
                        handle.write(block)
                        sha.update(block)
                        size += len(block)
                        if size - last_report >= 50 * 1024 * 1024:
                            print(f'{filename}: {size // (1024 * 1024)} MiB downloaded', flush=True)
                            last_report = size
                if expected and size != expected:
                    raise IOError(f'Incomplete download for {filename}')
                if expected_sha256 and sha.hexdigest() != expected_sha256:
                    raise IOError(f'Hash mismatch for pinned model file {filename}')
                temporary.replace(destination)
                return {'filename': filename, 'bytes': size, 'sha256': sha.hexdigest()}
        except (requests.RequestException, IOError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def restore_pinned_model(spec, directory):
    """Restore the evaluated revision, never silently switch to latest weights."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in spec["files"]:
        target = directory / item["filename"]
        checksum = hashlib.sha256()
        if target.exists():
            with target.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    checksum.update(block)
        if not target.exists() or checksum.hexdigest() != item["sha256"]:
            download(spec["repo"], spec["revision"], item["filename"], directory,
                     expected_sha256=item["sha256"])


def main():
    from huggingface_hub import HfApi
    manifest = MODELS / "manifest.json"
    models = json.loads(manifest.read_text()) if manifest.exists() else {}
    for name, repo in [('finbert', 'ProsusAI/finbert'),
                       ('embeddings', 'sentence-transformers/all-MiniLM-L6-v2')]:
        if name in models:
            spec = models[name]
            if spec["repo"] != repo:
                raise ValueError(f"Unexpected repository in pinned manifest for {name}")
            restore_pinned_model(spec, MODELS / spec["directory"])
            print(f"Verified {name} at pinned revision {spec['revision']}", flush=True)
            continue
        info = HfApi().model_info(repo, timeout=30)
        revision = info.sha
        available = {item.rfilename for item in info.siblings}
        weights = 'model.safetensors' if 'model.safetensors' in available else 'pytorch_model.bin'
        filenames = ['config.json', 'tokenizer.json', 'tokenizer_config.json',
                     'special_tokens_map.json', 'vocab.txt', weights]
        directory = MODELS / name
        directory.mkdir(parents=True, exist_ok=True)
        files = [download(repo, revision, filename, directory)
                 for filename in filenames if filename in available]
        models[name] = {'repo': repo, 'revision': revision, 'directory': name,
                        'downloaded_at': utc_now(), 'files': files}
        print(f'Downloaded {name} at revision {revision}', flush=True)
        write_json(MODELS / 'manifest.json', models)


if __name__ == '__main__':
    main()
