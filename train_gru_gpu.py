"""GPU-capable, epoch-checkpointed Tarjama GRU training (not a BLEU evaluation).

Run from Colab's /content/tarjama-ai after prepare_50k.py.
Use the same architecture and tokenizer for basic-vs-curated comparisons.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import sentencepiece as spm
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, Subset

from gru_model import GRUTranslator


def hash_file(path):
    h = sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class TranslationDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        self.samples = []
        excluded = 0
        with open(file_path, encoding='utf-8') as stream:
            for line in stream:
                pair = json.loads(line)
                src = tokenizer.encode(pair['en'], out_type=int) + [tokenizer.eos_id()]
                tgt = [tokenizer.bos_id()] + tokenizer.encode(pair['ar'], out_type=int) + [tokenizer.eos_id()]
                if len(src) > max_length or len(tgt) > max_length:
                    excluded += 1
                    continue
                self.samples.append((torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)))
        print(f'{file_path}: kept={len(self.samples):,}, length-excluded={excluded:,}')
        if not self.samples:
            raise ValueError(f'No eligible pairs in {file_path}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def make_collate(pad):
    def collate(samples):
        sources, targets = zip(*samples)
        src = pad_sequence(sources, batch_first=True, padding_value=pad)
        tgt = pad_sequence(targets, batch_first=True, padding_value=pad)
        steps = tgt.size(1) - 1
        return {
            'src_ids': src,
            'src_lengths': torch.tensor([len(x) for x in sources], dtype=torch.long),
            'src_padding_mask': src.eq(pad),
            'tgt_input_ids': tgt[:, :-1],
            'tgt_labels': tgt[:, 1:],
            'tgt_padding_mask': tgt[:, :-1].eq(pad),
            'tgt_causal_mask': torch.ones(steps, steps, dtype=torch.bool).triu(1),
        }
    return collate


def loader(ds, batch_size, shuffle, generator, collate, device):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=0, collate_fn=collate, pin_memory=device.type == 'cuda')


def train_or_validate(model, data_loader, criterion, device, pad, optimizer, grad_clip):
    training = optimizer is not None
    model.train(training)
    nll_sum, correct, tokens = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in data_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            labels = batch['tgt_labels']
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            count = int(labels.ne(pad).sum().item())
            if not count:
                continue
            loss_sum = criterion(logits.flatten(0, 1), labels.reshape(-1))
            loss = loss_sum / count
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; stopping rather than saving unreliable checkpoint')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            with torch.no_grad():
                nll_sum += float(loss_sum.detach().item())
                correct += int(((logits.argmax(-1) == labels) & labels.ne(pad)).sum().item())
                tokens += count
    if not tokens:
        raise RuntimeError('No valid labels')
    return {'token_nll': round(nll_sum / tokens, 5),
            'teacher_forced_token_accuracy': round(correct / tokens, 5),
            'target_tokens': tokens}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--max-train-pairs', type=int, default=512, help='0 = all')
    parser.add_argument('--max-val-pairs', type=int, default=128, help='0 = all')
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    a = parser.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.max_length < 8 or a.max_train_pairs < 0 or a.max_val_pairs < 0:
        parser.error('Invalid epochs/batch/length/sample count')
    if a.learning_rate <= 0 or a.grad_clip <= 0:
        parser.error('Learning rate and gradient clip must be > 0')
    return a


def choose_subset(ds, limit, seed):
    if not limit or limit >= len(ds):
        return ds
    indices = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:limit]
    return Subset(ds, indices.tolist())


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA selected but not available')
    print('DEVICE:', device, 'GPU:' + torch.cuda.get_device_name(0) if device.type == 'cuda' else '', flush=True)
    print('PyTorch:', torch.__version__, flush=True)

    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    pad = tokenizer.pad_id()
    train_all = TranslationDataset(args.train, tokenizer, args.max_length)
    val_all = TranslationDataset(args.validation, tokenizer, args.max_length)
    train_set = choose_subset(train_all, args.max_train_pairs, args.seed)
    val_set = choose_subset(val_all, args.max_val_pairs, args.seed + 1)
    collate = make_collate(pad)
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = loader(train_set, args.batch_size, True, train_generator, collate, device)
    val_loader = loader(val_set, args.batch_size, False, torch.Generator().manual_seed(args.seed + 1), collate, device)

    model = GRUTranslator(vocab_size=tokenizer.vocab_size(), pad_id=pad).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=pad, reduction='sum')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        'architecture': 'GRUTranslator (bidirectional GRU, additive attention)',
        'embedding_dim': 128, 'hidden_dim': 128,
        'vocab_size': tokenizer.vocab_size(),
        'train_path': args.train, 'validation_path': args.validation,
        'train_sha256': hash_file(args.train),
        'validation_sha256': hash_file(args.validation),
        'tokenizer_path': args.tokenizer, 'tokenizer_sha256': hash_file(args.tokenizer),
        'train_examples': len(train_set), 'validation_examples': len(val_set),
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'max_length': args.max_length, 'learning_rate': args.learning_rate,
        'seed': args.seed, 'grad_clip': args.grad_clip,
        'device': str(device), 'torch_version': str(torch.__version__),
        'train_subset_limit': args.max_train_pairs, 'validation_subset_limit': args.max_val_pairs,
        'parameter_count': sum(p.numel() for p in model.parameters()),
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print('TRAIN PAIRS:', len(train_set), '| VALIDATION PAIRS:', len(val_set), '| PARAMETERS:', config['parameter_count'], flush=True)
    best_val = float('inf')
    history = []

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        training = train_or_validate(model, train_loader, criterion, device, pad, optimizer, args.grad_clip)
        validation = train_or_validate(model, val_loader, criterion, device, pad, None, args.grad_clip)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        duration = time.perf_counter() - started
        row = {'epoch': epoch, 'train': training, 'validation': validation, 'epoch_seconds': round(duration, 2)}
        history.append(row)
        print(f'Epoch {epoch}/{args.epochs} | train NLL {training["token_nll"]:.4f} | '
              f'val NLL {validation["token_nll"]:.4f} | '
              f'val TF acc {validation["teacher_forced_token_accuracy"]:.2%} | {duration:.1f}s', flush=True)
        checkpoint = {'model_state_dict': model.state_dict(), 'config': config,
                      'epoch': epoch, 'validation_metrics': validation}
        if validation['token_nll'] < best_val:
            best_val = validation['token_nll']
            save_checkpoint(output_dir / 'best_gru.pt', checkpoint)
            print('  -> Saved BEST checkpoint', flush=True)
        save_checkpoint(output_dir / 'latest_gru.pt',
                        {**checkpoint, 'optimizer_state_dict': optimizer.state_dict()})
        (output_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
    print('DONE. Checkpoints:', output_dir, flush=True)
    print('Important: teacher-forced validation accuracy is NOT generated translation quality.', flush=True)


if __name__ == '__main__':
    main()
