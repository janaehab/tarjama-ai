"""Tarjama AI: reproducible GRU-attention training and validation pilot.

Usage (from the tarjama-ai project directory):
    python train_gru.py --max-train-pairs 256 --max-val-pairs 128 --epochs 2 --output-dir artifacts/gru_smoke

The validation metrics in this script are TEACHER-FORCED next-token metrics,
NOT free-running translation BLEU/chrF scores. Do not interpret them as such.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from build_dataloader import (
    TranslationDataset, collate_translation, PAD_ID, sp,
)
from gru_model import GRUTranslator


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', default='data/processed/train_pilot.jsonl')
    p.add_argument('--validation', default='data/processed/validation_64.jsonl')
    p.add_argument('--tokenizer', default='artifacts/tarjama_spm_pilot.model')
    p.add_argument('--output-dir', default='artifacts/gru_smoke')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-length', type=int, default=64)
    p.add_argument('--max-train-pairs', type=int, default=256,
                   help='0 uses all length-compatible training pairs')
    p.add_argument('--max-val-pairs', type=int, default=128,
                   help='0 uses all length-compatible validation pairs')
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--grad-clip', type=float, default=1.0)
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.max_length < 3 or a.threads < 1:
        p.error('epochs, batch-size, threads must be positive; max-length >= 3')
    if a.max_train_pairs < 0 or a.max_val_pairs < 0 or a.learning_rate <= 0:
        p.error('subset limits must be >= 0 and learning-rate must be > 0')
    if Path(a.tokenizer).resolve() != Path('artifacts/tarjama_spm_pilot.model').resolve():
        p.error('The imported build_dataloader.py uses the pilot tokenizer; keep --tokenizer at its default.')
    return a


def choose_subset(dataset, limit, seed):
    if not limit or limit >= len(dataset):
        return dataset
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=rng)[:limit].tolist()
    return Subset(dataset, indices)


def make_loader(dataset, batch_size, shuffle, seed):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=collate_translation, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, token_count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch['tgt_labels']
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            valid_count = int(labels.ne(PAD_ID).sum().item())
            if valid_count == 0:
                continue
            nll_sum = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            loss = nll_sum / valid_count
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss encountered; aborting to protect results.')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            with torch.no_grad():
                correct += int(((logits.argmax(-1) == labels) & labels.ne(PAD_ID)).sum().item())
                loss_sum += nll_sum.detach().item()
                token_count += valid_count
    if token_count == 0:
        raise RuntimeError('No non-padding target tokens were evaluated.')
    return {
        'token_nll': round(loss_sum / token_count, 5),
        'teacher_forced_token_accuracy': round(correct / token_count, 5),
        'target_tokens': token_count,
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cpu')  # AMD Radeon Windows setup: CPU-first, no CUDA assumption.

    print('\nLOADING TRAIN DATA')
    train_all = TranslationDataset(args.train, max_length=args.max_length)
    print('\nLOADING VALIDATION DATA')
    validation_all = TranslationDataset(args.validation, max_length=args.max_length)
    train_ds = choose_subset(train_all, args.max_train_pairs, args.seed)
    val_ds = choose_subset(validation_all, args.max_val_pairs, args.seed + 1)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('Train and validation splits must each have at least one example.')

    train_loader = make_loader(train_ds, args.batch_size, True, args.seed)
    val_loader = make_loader(val_ds, args.batch_size, False, args.seed + 1)

    model = GRUTranslator(vocab_size=sp.vocab_size(), pad_id=PAD_ID).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction='sum')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    param_count = sum(p.numel() for p in model.parameters())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')
    history = []

    config = {
        'architecture': 'GRUTranslator (bidirectional GRU, additive attention)',
        'embedding_dim': 128, 'hidden_dim': 128, 'vocab_size': sp.vocab_size(),
        'train_path': args.train, 'validation_path': args.validation,
        'tokenizer_path': args.tokenizer, 'tokenizer_sha256': sha256_file(args.tokenizer),
        'train_examples': len(train_ds), 'validation_examples': len(val_ds),
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'max_length': args.max_length, 'learning_rate': args.learning_rate,
        'seed': args.seed, 'grad_clip': args.grad_clip,
        'device': str(device), 'torch_version': str(torch.__version__),
        'train_subset_limit': args.max_train_pairs, 'validation_subset_limit': args.max_val_pairs,
        'parameter_count': param_count,
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print('\nGRU TRAINING PILOT')
    print(f'Device: {device} | Parameters: {param_count:,} | Vocab: {sp.vocab_size():,}')
    print(f'Train pairs: {len(train_ds):,} | Validation pairs: {len(val_ds):,}')
    print('Metrics below are TEACHER-FORCED token measures, NOT translation BLEU/chrF.\n')

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, args.grad_clip)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        seconds = round(time.perf_counter() - start, 2)
        row = {'epoch': epoch, 'train': train_metrics, 'validation': val_metrics, 'epoch_seconds': seconds}
        history.append(row)
        print(f'Epoch {epoch:>2}/{args.epochs} | '
              f'train NLL {train_metrics["token_nll"]:.4f} | '
              f'val NLL {val_metrics["token_nll"]:.4f} | '
              f'val teacher-forced acc {val_metrics["teacher_forced_token_accuracy"]:.2%} | '
              f'{seconds:.1f}s', flush=True)

        if val_metrics['token_nll'] < best_val:
            best_val = val_metrics['token_nll']
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'epoch': epoch,
                'validation_metrics': val_metrics,
            }, output_dir / 'best_gru.pt')
            print('  -> Saved best validation-loss checkpoint', flush=True)
        (output_dir / 'history.json').write_text(
            json.dumps(history, indent=2) + '\n', encoding='utf-8'
        )

    print('\nCompleted. Files:', output_dir / 'best_gru.pt', 'and history.json')
    print('CAUTION: This is a pilot. No BLEU/chrF or genuine translation quality was measured.')


if __name__ == '__main__':
    main()
