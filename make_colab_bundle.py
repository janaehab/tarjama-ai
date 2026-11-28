"""Package only Tarjama AI source + train/validation data needed for Colab.
Run in the existing tarjama-ai directory: python make_colab_bundle.py
"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

FILES = [
    'gru_model.py',
    'prepare_50k.py',
    'train_gru_gpu.py',
    'data/expanded_50k/train_base.jsonl',
    'data/expanded_50k/quality_flags.jsonl',
    'data/expanded_50k/expansion_report.json',
    'data/processed/validation_original.jsonl',
]
OUT = Path('tarjama_colab_bundle.zip')


def hash_file(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    missing = [p for p in FILES if not Path(p).is_file()]
    if missing:
        raise SystemExit('Missing required files:\n' + '\n'.join(missing))

    report = json.loads(Path(FILES[5]).read_text(encoding='utf-8'))
    expected = report.get('base_sha256')
    actual = hash_file(Path(FILES[3]))
    if expected and actual != expected:
        raise SystemExit('SHA-256 mismatch: train_base.jsonl differs from the expansion report')

    with ZipFile(OUT, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in FILES:
            archive.write(path, path)
    with ZipFile(OUT) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise SystemExit(f'Archive verification failed on: {corrupt}')

    print('READY:', OUT.resolve())
    print('Size:', round(OUT.stat().st_size / 1024 / 1024, 2), 'MiB')
    print('Included files:', len(FILES))
    print('Training pairs in source report:', report.get('counts', {}).get('retained'))
    print('Training file SHA-256:', actual)
    print('Validation is from its original separate split; the official test set is not included.')
    print('Next: upload the ZIP to Google Drive in MyDrive/TarjamaAI/.')


if __name__ == '__main__':
    main()
