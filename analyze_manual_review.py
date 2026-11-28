"""Analyze Tarjama AI's stratified, training-only human translation review.

Run from the tarjama-ai repository root:
    python analyze_manual_review.py

Does not alter the review CSV or any training/validation/test data.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

INPUT = Path('data/curation_pilot/manual_review.csv')
OUTPUT = Path('results/manual_review_analysis.json')
CATEGORIES = ('random_retained', 'flagged_retained', 'automatically_excluded')
LABELS = {0: 'incorrect', 1: 'partial', 2: 'acceptable'}


def score_from_cell(value):
    value = (value or '').strip()
    match = re.match(r'^([012])(?:\b|\s|$)', value)
    return int(match.group(1)) if match else None


def summarize(rows):
    ratings = Counter(row['rating'] for row in rows if row['rating'] is not None)
    return {
        'reviewed': len(rows),
        'rated': sum(ratings.values()),
        'acceptable_2': ratings[2],
        'partial_1': ratings[1],
        'incorrect_0': ratings[0],
        'unrated': len(rows) - sum(ratings.values()),
    }


def main():
    if not INPUT.exists():
        raise SystemExit(f'Cannot find {INPUT}. Keep this script in the tarjama-ai folder.')
    with INPUT.open('r', encoding='utf-8-sig', newline='') as f:
        data = list(csv.DictReader(f))

    records = []
    for index, raw in enumerate(data, start=2):
        rating = score_from_cell(raw.get('human_alignment_rating_0_to_2'))
        suspicious_excel_cell = any('#NAME?' in (raw.get(k) or '') for k in ('english', 'arabic'))
        records.append({
            'csv_line': index,
            'category': (raw.get('category') or '').strip(),
            'rating': rating,
            'suspicious_excel_cell': suspicious_excel_cell,
            'rejection_reasons': (raw.get('rejection_reasons') or '').strip(),
            'flags': (raw.get('flags') or '').strip(),
        })

    by_group = {}
    by_group_without_excel_errors = {}
    for category in CATEGORIES:
        group = [r for r in records if r['category'] == category]
        by_group[category] = summarize(group)
        by_group_without_excel_errors[category] = summarize(
            [r for r in group if not r['suspicious_excel_cell']]
        )

    by_rejection_reason = {}
    excluded = [r for r in records if r['category'] == 'automatically_excluded']
    for reason in ('exceeds_token_limit', 'extreme_character_length_ratio'):
        group = [r for r in excluded if reason in r['rejection_reasons'].split('|') or reason in r['rejection_reasons'].split(';') or reason == r['rejection_reasons']]
        by_rejection_reason[reason] = summarize(group)

    report = {
        'purpose': 'Training-only stratified human review; sample not representative of the full dataset.',
        'total': summarize(records),
        'by_group': by_group,
        'by_group_excluding_potential_excel_corruption': by_group_without_excel_errors,
        'excluded_by_reason': by_rejection_reason,
        'suspicious_excel_error_rows': [r['csv_line'] for r in records if r['suspicious_excel_cell']],
        'method': 'Scores parsed from leading 0/1/2, including annotations. #NAME? rows retained in raw summaries but excluded from sensitivity summaries. No data filters or labels inferred for unseen pairs.',
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print('HUMAN ALIGNMENT REVIEW')
    print('=' * 57)
    print('Total:', report['total'])
    for category, counts in by_group.items():
        print(f'{category:25} {counts}')
    print('\nExcluded examples by rejection reason:')
    for reason, counts in by_rejection_reason.items():
        print(f'  {reason}: {counts}')
    print('\nPossible spreadsheet-corrupted CSV lines:', report['suspicious_excel_error_rows'])
    print('Ignoring those lines (sensitivity check):')
    for category, counts in by_group_without_excel_errors.items():
        print(f'  {category:25} {counts}')
    print(f'\nReport saved to {OUTPUT}. Original data unchanged.')


if __name__ == '__main__':
    main()
