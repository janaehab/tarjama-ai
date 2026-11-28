"""Inspect Tarjama's first GRU generation results and sample alignment quality.

Run from the tarjama-ai project directory:
    python diagnose_gru_pilot.py

Reads existing local files only. Does not train or modify the dataset.
"""
from collections import Counter
from pathlib import Path
import json
import random
import statistics

GENERATION_PATH = Path('results/gru_smoke_generation.json')
TRAIN_PATH = Path('data/processed/train_pilot.jsonl')
SEED = 2026


def load_jsonl(path):
    with path.open(encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


def preview(text, limit=130):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit-1] + '…'


def main():
    if not GENERATION_PATH.is_file() or not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f'Expected {GENERATION_PATH} and {TRAIN_PATH}; run from your tarjama-ai folder.'
        )
    result = json.loads(GENERATION_PATH.read_text(encoding='utf-8'))
    generated = result['examples']
    if not generated:
        raise ValueError('No generated translations in evaluation results.')
    predictions = [r['prediction'].strip() for r in generated]
    counts = Counter(predictions)
    lengths = [r['generated_token_count_excluding_eos'] for r in generated]
    most_common_text, most_common_count = counts.most_common(1)[0]

    print('\nGRU GENERATION DIAGNOSTIC')
    print('=' * 55)
    print('Examples evaluated:', len(generated))
    print('Unique output strings:', len(counts))
    print('Most common output:', repr(most_common_text))
    print('Most common output frequency:', f'{most_common_count}/{len(generated)} ({most_common_count/len(generated):.1%})')
    print('Empty outputs:', sum(not p for p in predictions))
    print('Average generated subword tokens:', round(statistics.mean(lengths), 2))
    print('Median generated subword tokens:', statistics.median(lengths))
    print('EOS reached:', sum(bool(r['ended_with_eos']) for r in generated), '/', len(generated))
    print('\nTOP GENERATED OUTPUTS')
    for text, count in counts.most_common(8):
        print(f'  {count:>3} x {preview(repr(text), 85)}')

    pairs = load_jsonl(TRAIN_PATH)
    rng = random.Random(SEED)
    regular = [p for p in pairs if len(p['en'].split()) >= 3 and len(p['ar'].split()) >= 3]
    suspicious = [
        p for p in pairs if p['ar'] and p['en'] and
        (len(p['en']) / len(p['ar']) > 3 or len(p['en']) / len(p['ar']) < 1 / 3)
    ]
    print('\nTRAINING-PAIR ALIGNMENT SPOT CHECK')
    print('=' * 55)
    print('These are for HUMAN review; a flag is not proof of an error.')
    print(f'Training pairs in file: {len(pairs)}; extreme character-length ratios: {len(suspicious)}')
    for heading, pool, take in [
        ('Random examples', regular, 8),
        ('Extreme length-ratio examples', suspicious, 6),
    ]:
        print('\n' + heading + ':')
        sample = rng.sample(pool, min(take, len(pool)))
        for i, row in enumerate(sample, 1):
            print(f'{i:>2}. EN: {preview(row["en"])}')
            print(f'    AR: {preview(row["ar"])}')
    print('\nNo files were changed. Do not select, alter, or filter validation/test')
    print('examples based on the model\'s predictions.')


if __name__ == '__main__':
    main()
