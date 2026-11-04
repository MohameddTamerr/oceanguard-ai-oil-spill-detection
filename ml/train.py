"""Four controlled experiments with a separate bounded smoke/benchmark mode."""
import argparse
import csv
import gc
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from core import SARSet, CLASSES, create_model, loss_for, confusion_update, scores, mask_directory, paired_files
from validate_data import audit

EXPERIMENTS = {'U1': ('unet', 'ce'), 'U2': ('unet', 'ce_dice'), 'D1': ('deeplab', 'ce'), 'D2': ('deeplab', 'ce_dice')}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def device_info(device):
    result = {'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'device': str(device)}
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        result.update(name=torch.cuda.get_device_name(device), free_mib=free / 2**20, total_mib=total / 2**20)
        x = torch.randn(32, 32, device=device)
        (x @ x).sum().item()
        torch.cuda.synchronize()
        result['cuda_compute_passed'] = True
    return result


def phase(model, loader, device, mode, optimizer=None, scaler=None, accumulate=1, amp=False, limit=0, freeze_bn=False, progress=False, description=None, on_batch=None):
    training = optimizer is not None
    model.train(training)
    if training and freeze_bn:
        # DeepLab ASPP has pooled 1x1 BatchNorm, which cannot train at batch=1.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    matrix = torch.zeros(5, 5, dtype=torch.long, device=device)
    total_loss = torch.zeros((), device=device)
    count = group_count = steps = skipped_steps = 0
    batches = min(len(loader), limit) if limit else len(loader)
    if training:
        optimizer.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    iterator = iter(loader)
    batch_seconds = []
    indexes = range(batches)
    if progress:
        from tqdm.auto import tqdm
        indexes = tqdm(indexes, desc=description or ('Train' if training else 'Evaluate'), unit='batch', leave=False)
    for index in indexes:
        batch_start = time.perf_counter()
        x, y = next(iterator)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if training and hasattr(model, 'encoder'):
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.train(not (freeze_bn or x.size(0) == 1))
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = loss_for(logits, y, mode)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite {mode} loss at batch {index + 1}')
        n = x.size(0)
        if training:
            scaler.scale(loss * n).backward()
            group_count += n
            if (index + 1) % accumulate == 0 or index + 1 == batches:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(group_count)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                group_count = 0
                if scaler.get_scale() < previous_scale:
                    skipped_steps += 1
                else:
                    steps += 1
        total_loss += loss.detach().float() * n
        count += n
        confusion_update(matrix, logits.detach(), y)
        if on_batch is not None:
            on_batch(logits.detach(), y)
        del logits, loss, x, y
        if limit:
            if device.type == 'cuda':
                torch.cuda.synchronize()
            batch_seconds.append(time.perf_counter() - batch_start)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return {'loss': float(total_loss / max(count, 1)), **scores(matrix), 'seconds': seconds,
            'samples': count, 'batches': batches, 'optimizer_steps': steps,
            'amp_skipped_steps': skipped_steps,
            'seconds_per_batch': seconds / max(batches, 1),
            'timed_batch_seconds': batch_seconds,
            'free_mib_after': torch.cuda.mem_get_info()[0] / 2**20 if device.type == 'cuda' else None,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20 if device.type == 'cuda' else None}


def save_history(folder, history):
    write_json(folder / 'history.json', history)
    rows = []
    for item in history:
        row = {'epoch': item['epoch']}
        for split in ('train', 'val'):
            for key in ('loss', 'miou', 'mean_dice', 'accuracy', 'seconds'):
                row[f'{split}_{key}'] = item[split][key]
            for index, name in enumerate(CLASSES):
                for key in ('iou', 'dice'):
                    row[f'{split}_{key}_{name}'] = item[split][key][index]
        rows.append(row)
    with (folder / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('loss', 'miou', 'mean_dice', 'accuracy'):
        fig, ax = plt.subplots()
        for split in ('train', 'val'):
            ax.plot([r['epoch'] for r in history], [r[split][metric] for r in history], label=split)
        ax.set(xlabel='Epoch', ylabel=metric)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f'{metric}.png')
        plt.close(fig)


def run_experiment(args, tag, names, split, device, fingerprint):
    kind, loss_name = EXPERIMENTS[tag]
    seed_all(args.seed)
    folder = Path(args.out) / tag
    folder.mkdir(parents=True, exist_ok=True)
    normalization = 'imagenet' if kind == 'deeplab' else 'none'
    config = {key: getattr(args, key) for key in ('size', 'batch', 'accumulate', 'lr', 'seed', 'encoder', 'amp', 'workers', 'patience', 'min_delta')}
    config.update(experiment=tag, normalization=normalization, fingerprint=fingerprint, split=split, test_unknown_policy='ignore_255')
    last_path = folder / 'last.pt'
    checkpoint = None
    if args.resume:
        if not last_path.exists():
            raise ValueError(f'Cannot resume: missing {last_path}')
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
        if checkpoint['config'] != config:
            raise ValueError(f'Resume configuration/dataset differs for {tag}; use original settings/data')
        if not (folder / 'best.pt').exists():
            raise ValueError(f'Resume also needs {folder / "best.pt"}')
    elif (folder / 'best.pt').exists() or last_path.exists():
        raise ValueError(f'{folder} already has checkpoints. Use --resume or a new --out directory')
    model = create_model(kind, pretrained=kind == 'deeplab' and checkpoint is None, encoder=args.encoder).to(device)
    provenance = checkpoint['pretrained'] if checkpoint else {'requested': kind == 'deeplab', 'source': 'ImageNet' if kind == 'deeplab' else None, 'loaded': kind == 'deeplab'}
    if kind == 'deeplab':
        print(f'{tag}: ImageNet encoder weights {"restored from checkpoint" if checkpoint else "successfully loaded (no random fallback)"}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda', init_scale=1024.)
    def loader(part, augment=False):
        dataset = SARSet(Path(args.data) / part / 'images', mask_directory(Path(args.data) / part), names[part], args.size, augment, normalization, ignore_unknown=part == 'test')
        if part == 'train':
            dataset.names = split['train'] if augment else split['val']
        options = dict(batch_size=args.batch, shuffle=augment, num_workers=args.workers,
                       pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
        if args.workers:
            options.update(prefetch_factor=1, persistent_workers=False)
        return DataLoader(dataset, **options)
    train, val = loader('train', True), loader('train')
    history, best, best_epoch, stale = [], -1., 0, 0
    if checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, best, best_epoch, stale = (checkpoint[k] for k in ('history', 'best', 'best_epoch', 'stale'))
        random.setstate(checkpoint['rng_python'])
        np.random.set_state(checkpoint['rng_numpy'])
        torch.set_rng_state(checkpoint['rng_torch'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['rng_cuda'])
        del checkpoint
    freeze_bn = kind == 'deeplab' and args.batch == 1
    if freeze_bn:
        print(f'{tag}: batch=1 freezes BatchNorm running statistics (pretrained encoder, initial decoder stats); affine weights remain trainable', flush=True)
    first = len(history) + 1
    stop = first if args.smoke_batches else args.epochs
    warmup = None
    if args.smoke_batches and args.warmup_batches:
        warmup = phase(model, train, device, loss_name, optimizer, scaler, 1,
                       args.amp and device.type == 'cuda', args.warmup_batches, freeze_bn)
        if warmup['optimizer_steps'] < 1:
            raise RuntimeError('Warmup optimizer step skipped; cannot verify memory with initialized optimizer state')
    for epoch in range(first, stop + 1):
        if args.patience and stale >= args.patience:
            break
        initial_parameter = next(model.parameters()).detach().cpu().clone() if args.smoke_batches else None
        tr = phase(model, train, device, loss_name, optimizer, scaler, args.accumulate,
                   args.amp and device.type == 'cuda', args.smoke_batches, freeze_bn,
                   progress=getattr(args, 'progress', False), description=f'{tag} epoch {epoch} train')
        va = phase(model, val, device, loss_name, amp=args.amp and device.type == 'cuda', limit=args.smoke_batches,
                   progress=getattr(args, 'progress', False), description=f'{tag} epoch {epoch} validation')
        history.append({'epoch': epoch, 'train': tr, 'val': va})
        print(f'{tag} epoch {epoch}: train loss={tr["loss"]:.5f}, val loss={va["loss"]:.5f}, val mIoU={va["miou"]:.5f}, {tr["seconds"] + va["seconds"]:.1f}s', flush=True)
        if args.smoke_batches:
            parameters_changed = not torch.equal(initial_parameter, next(model.parameters()).detach().cpu())
            if tr['optimizer_steps'] < 1 or not parameters_changed:
                raise RuntimeError('Smoke test produced no verified optimizer update; inspect AMP overflow/gradients')
            # Exclude the first batch's CUDA kernel/algorithm warmup from the extrapolation.
            def estimate_batch(phase_result):
                times = phase_result['timed_batch_seconds']
                return sum(times[1:] or times) / len(times[1:] or times)
            record = {'experiment': tag, 'smoke_only': True, 'pretrained': provenance,
                      'parameter_update_verified': parameters_changed,
                      'warmup': warmup,
                      'model_device': str(next(model.parameters()).device), 'batch': args.batch,
                      'accumulate': args.accumulate, 'amp': scaler.is_enabled(), 'train': tr, 'val': va,
                      'estimated_epoch_seconds': estimate_batch(tr) * len(train) + estimate_batch(va) * len(val),
                      'estimate_caveat': 'Very short extrapolation from batches after first warmup, includes data loading; excludes checkpoint/plots/test/download time. Not an epoch measurement; laptop thermals can change speed.'}
            record['estimated_25_epoch_seconds'] = 25 * record['estimated_epoch_seconds']
            write_json(folder / 'benchmark.json', record)
            del model, optimizer, scaler, train, val
            return record
        improved = va['miou'] > best
        significant = va['miou'] > best + args.min_delta
        stale = 0 if significant else stale + 1
        metadata = {'model': kind, 'encoder': args.encoder if kind == 'deeplab' else None,
                    'size': args.size, 'classes': CLASSES, 'experiment': tag, 'normalization': normalization, 'pretrained': provenance,
                    'training_config': config,
                    'training_plan': {'max_epochs': args.epochs, 'val_fraction': args.val_fraction, 'device': str(device),
                                      'optimizer': {'name': 'AdamW', **optimizer.defaults},
                                      'scheduler': None, 'amp_initial_scale': 1024.,
                                      'cudnn_deterministic': torch.backends.cudnn.deterministic,
                                      'cudnn_benchmark': torch.backends.cudnn.benchmark}}
        if improved:
            best, best_epoch = va['miou'], epoch
            atomic_save({'state_dict': model.state_dict(), **metadata, 'epoch': epoch, 'val': va}, folder / 'best.pt')
        state = {'state_dict': model.state_dict(), **metadata, 'config': config, 'optimizer': optimizer.state_dict(),
                 'scaler': scaler.state_dict(), 'history': history, 'best': best, 'best_epoch': best_epoch, 'stale': stale,
                 'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(), 'rng_torch': torch.get_rng_state(),
                 'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
        atomic_save(state, last_path)
        del state
        save_history(folder, history)
    if not history:
        raise ValueError('No epochs to execute')
    best_state = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_state['state_dict'])
    del best_state
    test = None if getattr(args, 'defer_test', False) else phase(model, loader('test'), device, loss_name, amp=args.amp and device.type == 'cuda', progress=getattr(args, 'progress', False), description=f'{tag} final test')
    record = {'experiment': tag, 'model': kind, 'loss': loss_name, 'pretrained': provenance,
              'best_epoch': best_epoch, 'best_val_miou': best, 'epochs_completed': len(history),
              'early_stopped': len(history) < args.epochs, 'test': test, 'test_evaluated': test is not None}
    write_json(folder / 'results.json', record)
    del model, optimizer, scaler, train, val
    return record


def make_split(groups, seed, val_fraction):
    groups = [list(group) for group in groups]
    np.random.default_rng(seed).shuffle(groups)
    if len(groups) < 2:
        raise ValueError('Need at least two distinct image groups')
    target = max(1, int(sum(map(len, groups)) * val_fraction))
    validation, training = [], []
    for index, group in enumerate(groups):
        (validation if len(validation) < target and index < len(groups) - 1 else training).extend(group)
    return {'train': training, 'val': validation, 'seed': seed}


def run(args):
    if min(args.epochs, args.batch, args.size, args.accumulate) < 1 or args.size % 32:
        raise ValueError('epochs/batch/accumulate must be positive; size must be a positive multiple of 32')
    if not 0 < args.val_fraction < 1 or args.workers < 0 or args.smoke_batches < 0 or args.patience < 0 or args.lr <= 0:
        raise ValueError('Invalid validation fraction, workers, smoke batches, patience or learning rate')
    if args.smoke_batches and args.resume:
        raise ValueError('Smoke mode does not resume full-training checkpoints')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Install CUDA-enabled PyTorch (see README).')
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = device_info(device)
    write_json(out / 'environment.json', info)
    print(json.dumps(info, indent=2), flush=True)
    report = audit(args.data)
    write_json(out / 'dataset_audit.json', report)
    invalid_training = [row for row in report['invalid_masks'] if Path(row['file']).is_relative_to(Path(args.data) / 'train')]
    if invalid_training:
        raise ValueError('Invalid training mask labels; see dataset_audit.json. Fix annotations before training.')
    if report['invalid_masks']:
        print('WARNING: unknown TEST annotation colors will be ignored as label 255, excluded from loss/metrics; originals remain intact. See dataset_audit.json.', flush=True)
    if report['cross_split_duplicates']:
        raise ValueError('Duplicate image content between train and test; see dataset_audit.json. Resolve leakage before training.')
    names = {part: [im.name for im, mask in paired_files(Path(args.data) / part / 'images', mask_directory(Path(args.data) / part))] for part in ('train', 'test')}
    split = make_split(report['train_groups'], args.seed, args.val_fraction)
    class_pixels = report['splits']['train']['per_image_class_pixels']
    write_json(out / 'split_class_pixels.json', {part: dict(zip(CLASSES, np.sum([class_pixels[name] for name in split[part]], axis=0).tolist())) for part in ('train', 'val')})
    split_path = out / 'split.json'
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError('Existing split differs; use a new output directory')
    write_json(split_path, split)
    summary = {}
    summary_path = out / ('smoke_summary.json' if args.smoke_batches else 'summary.json')
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        summary = {r['experiment']: r for r in previous}
    for tag in args.experiments:
        try:
            summary[tag] = run_experiment(args, tag, names, split, device, report['fingerprint'])
            write_json(summary_path, list(summary.values()))
        finally:
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    print(f'Saved to {out}. Smoke mode: {bool(args.smoke_batches)}', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', default='runs')
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--accumulate', type=int, default=4, help='Effective batch is batch * accumulate; BatchNorm sees physical batch')
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val-fraction', type=float, default=.15)
    p.add_argument('--workers', type=int, default=0, help='Windows-safe default; try 2 after benchmarking')
    p.add_argument('--encoder', default='resnet34')
    p.add_argument('--experiments', nargs='+', choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='cuda')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--patience', type=int, default=7, help='0 disables early stopping')
    p.add_argument('--min-delta', type=float, default=0.)
    p.add_argument('--resume', action='store_true', help='Resume selected experiments from out/TAG/last.pt')
    p.add_argument('--smoke-batches', type=int, default=0, help='Only N train + N validation batches per experiment; no test evaluation/checkpoints')
    p.add_argument('--warmup-batches', type=int, choices=[0, 1], default=0, help='Smoke only: initialize optimizer state before measured batches')
    p.add_argument('--progress', action='store_true', help='Show training/evaluation batch progress bars')
    p.add_argument('--defer-test', action='store_true', help='Select best checkpoint now; evaluate held-out test later')
    return p


if __name__ == '__main__':
    try:
        run(parser().parse_args())
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        raise SystemExit(f'CUDA out of memory: {error}\nClose GPU inference/apps. Try --batch 1 --accumulate 8 (size 256, AMP on). Last completed epoch is retained. Use a new --out if changing batch settings; resume requires original settings.') from error
