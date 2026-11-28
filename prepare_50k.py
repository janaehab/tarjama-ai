"""Prepare a shared 8k SentencePiece tokenizer and 64-token paired cohorts.

This is a TRAIN-ONLY tokenizer fit. The original official validation references
remain unchanged; a separate length-compatible validation view is generated.
The basic matched cohort and curated cohort contain the same number of pairs,
with exactly the same tokenizer and source training pool.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import unicodedata

import sentencepiece as spm


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text or '').split())


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--train', default='data/expanded_50k/train_base.jsonl')
    cli.add_argument('--flags', default='data/expanded_50k/quality_flags.jsonl')
    cli.add_argument('--validation', default='data/processed/validation_original.jsonl')
    cli.add_argument('--out', default='data/prepared_50k')
    cli.add_argument('--tokenizer-prefix', default='artifacts/tarjama_spm_50k')
    cli.add_argument('--vocab-size', type=int, default=8000)
    cli.add_argument('--max-length', type=int, default=64)
    cli.add_argument('--seed', type=int, default=42)
    args = cli.parse_args()
    if args.vocab_size < 256 or args.max_length < 8:
        cli.error('Vocabulary >= 256 and max length >= 8 are required.')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = Path(args.tokenizer_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    train_path, val_path = Path(args.train), Path(args.validation)
    rows = list(read_jsonl(train_path))
    if not rows:
        raise RuntimeError('Empty training dataset')
    ids = [row.get('index') for row in rows]
    if len(set(ids)) != len(ids) or any(index is None for index in ids):
        raise RuntimeError('Every expanded training example needs a unique index')

    # Fit vocabulary on TRAINING text only. Shared across both model cohorts.
    corpus = out / 'tokenizer_training_corpus.txt'
    with corpus.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(normalize(row['en']) + '\n')
            stream.write(normalize(row['ar']) + '\n')

    print(f'Training 8k-style shared SentencePiece tokenizer on {len(rows):,} pairs...', flush=True)
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(prefix),
        vocab_size=args.vocab_size, model_type='unigram',
        character_coverage=1.0, normalization_rule_name='identity',
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        hard_vocab_limit=False,
    )
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + '.model')

    def eligible(en, ar):
        en_ids = sp.encode(en, out_type=int)
        ar_ids = sp.encode(ar, out_type=int)
        return len(en_ids) + 1 <= args.max_length and len(ar_ids) + 2 <= args.max_length

    flagged_extreme = {
        row['index'] for row in read_jsonl(Path(args.flags))
        if 'extreme_character_length_ratio' in row.get('flags', [])
    }
    basic, curated = [], []
    for row in rows:
        en, ar = normalize(row['en']), normalize(row['ar'])
        if not eligible(en, ar):
            continue
        example = {'en': en, 'ar': ar, 'index': row['index']}
        basic.append(example)
        if row['index'] not in flagged_extreme:
            curated.append(example)

    if not curated:
        raise RuntimeError('No curated pairs survived')
    # Equal example counts in the baseline and curated cohorts.
    rng = random.Random(args.seed)
    selected = sorted(rng.sample(range(len(basic)), k=len(curated)))
    matched = [basic[i] for i in selected]
    write_jsonl(out / 'train_basic_64.jsonl', basic)
    write_jsonl(out / 'train_basic_matched_64.jsonl', matched)
    write_jsonl(out / 'train_curated_64.jsonl', curated)

    validation = list(read_jsonl(val_path))
    valid_eligible = []
    for pair in validation:
        en, ar = normalize(pair['en']), normalize(pair['ar'])
        if en and ar and eligible(en, ar):
            valid_eligible.append({'en': en, 'ar': ar})
    if not valid_eligible:
        raise RuntimeError('No validation pairs fit current tokenizer and length limit')
    write_jsonl(out / 'validation_64.jsonl', valid_eligible)

    stats = {
        'training_source': str(train_path),
        'training_source_sha256': digest(train_path),
        'validation_source': str(val_path),
        'validation_source_sha256': digest(val_path),
        'tokenizer_path': str(prefix) + '.model',
        'tokenizer_sha256': digest(Path(str(prefix) + '.model')),
        'vocabulary_size': sp.vocab_size(),
        'tokenizer_trained_only_on_training_text': True,
        'tokenizer_shared_between_conditions': True,
        'max_sequence_length': args.max_length,
        'base_source_pairs': len(rows),
        'base_length_eligible': len(basic),
        'curated_length_eligible': len(curated),
        'base_matched_pairs': len(matched),
        'extreme_ratio_flagged_in_source': len(flagged_extreme),
        'official_validation_pairs': len(validation),
        'length_eligible_validation_pairs': len(valid_eligible),
        'validation_coverage_percent': round(100 * len(valid_eligible) / len(validation), 2),
        'quality_filter': 'only remove extreme_character_length_ratio after common 64-token cap',
        'note': 'Validation references not used for tokenizer fitting; lengths depend on newly trained tokenizer.',
    }
    (out / 'preparation_report.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\nPREPARATION REPORT')
    for key, value in stats.items():
        print(f'  {key}: {value}')
    print('\nNext step: short CUDA training smoke run (not full training yet).')


if __name__ == '__main__':
    main()
