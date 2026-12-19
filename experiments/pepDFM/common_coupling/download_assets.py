"""Download pinned official peptide inputs with HTTP fallback and resumable retries."""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
from pathlib import Path
import hashlib
import json
import time
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'runs/pep_assets'
BUNDLE = OUT / 'MOG-DFM'
REV = 'fe115ca03bb2dab2f5aac2f2fbaae56e65c876d6'
NAMES = [f'dataset/tokenized_peptide/{split}/{name}' for split in ('train', 'val', 'test')
         for name in ('data-00000-of-00001.arrow', 'dataset_info.json', 'state.json')]
NAMES += ['classifier_ckpt/'+name for name in ('best_model_hemolysis.json', 'best_model_nonfouling.json',
          'best_model_solubility.json', 'best_model_half_life.pth', 'binding_affinity_unpooled.pt')]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(not (BUNDLE/name).exists() for name in NAMES):
        HfApi().auth_check(repo_id='ChatterjeeLab/MOG-DFM', repo_type='model')
    previous = json.loads((ROOT/'experiments/pepDFM/tests/reference_pair_report.json').read_text())['inputs_sha256']
    records = []
    for name in NAMES:
        remote_name = name.replace('best_model_half_life.pth', 'best_model_half_life_old.pth')
        dest = BUNDLE/name
        if dest.is_symlink() and not dest.exists():
            dest.unlink()
        if not dest.exists():
            for attempt in range(8):
                try:
                    cached = hf_hub_download('ChatterjeeLab/MOG-DFM', remote_name, revision=REV,
                                             cache_dir=str(OUT/'http_cache'))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # Avoid a second multi-GB copy on this filesystem.
                    if not dest.exists():
                        os.link(Path(cached).resolve(), dest)
                    break
                except Exception as exc:
                    print(f'Retry {attempt+1}/8 {name}: {type(exc).__name__}', flush=True)
                    if attempt == 7:
                        raise
                    time.sleep(min(5*(attempt+1), 30))
        digest = sha(dest)
        expected = previous.get('MOG-DFM/'+name)
        expected = {
            'classifier_ckpt/best_model_half_life.pth': 'f80f1b20e90ba30503804c738aad4b3bb253424ff2e6e8a86c8e13a2fa1669f9',
            'classifier_ckpt/binding_affinity_unpooled.pt': 'fc28ae9f09b981b07547a773ca2e07f241cb08b3b8aa901e66627ff153f3aa8b',
        }.get(name, expected)
        if expected and digest != expected:
            raise ValueError('Dataset checksum mismatch: '+name)
        records.append(dict(path=name, remote_path=remote_name, sha256=digest, expected_sha256=expected, bytes=dest.stat().st_size))
        print('Verified', name, dest.stat().st_size, flush=True)
        (OUT/'property_download_progress.json').write_text(json.dumps(records, indent=2)+'\n')
    manifest = dict(repository='ChatterjeeLab/MOG-DFM', revision=REV, files=records, status='complete')
    (OUT/'property_download_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
