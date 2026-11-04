"""Bounded CUDA smoke tests; never performs full training or writes model checkpoints."""
import argparse
import gc
from pathlib import Path
import torch
from core import mask_directory, paired_files
from train import parser, run_experiment, make_split, device_info, write_json, EXPERIMENTS
from validate_data import audit


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--data', default='data')
    options.add_argument('--out', default='runs_smoke')
    options.add_argument('--batches', type=int, choices=[1, 2], default=2)
    options.add_argument('--batch-sizes', nargs='+', type=int, choices=[1, 2], default=[2, 1])
    options.add_argument('--warmup-batches', type=int, choices=[0, 1], default=1)
    opts = options.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable: install CUDA-enabled PyTorch first.')
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    root = Path(opts.out)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'environment.json', device_info(torch.device('cuda')))
    report = audit(opts.data)
    write_json(root / 'dataset_audit.json', report)
    if report['cross_split_duplicates'] or any(Path(row['file']).is_relative_to(Path(opts.data) / 'train') for row in report['invalid_masks']):
        raise SystemExit('Training data validation failed; see dataset_audit.json')
    names = {part: [im.name for im, mask in paired_files(Path(opts.data) / part / 'images', mask_directory(Path(opts.data) / part))] for part in ('train', 'test')}
    split = make_split(report['train_groups'], 42, .15)
    write_json(root / 'split.json', split)
    import numpy as np
    from core import CLASSES
    counts = report['splits']['train']['per_image_class_pixels']
    write_json(root / 'split_class_pixels.json', {part: dict(zip(CLASSES, np.sum([counts[name] for name in split[part]], axis=0).tolist())) for part in ('train', 'val')})
    results = []
    for batch in opts.batch_sizes:
        args = parser().parse_args(['--data', opts.data, '--out', str(root / f'batch{batch}'),
                                    '--batch', str(batch), '--accumulate', str(8 // batch),
                                    '--smoke-batches', str(opts.batches), '--warmup-batches', str(opts.warmup_batches)])
        for tag in EXPERIMENTS:
            try:
                result = run_experiment(args, tag, names, split, torch.device('cuda'), report['fingerprint'])
                result['passed'] = True
                results.append(result)
            except Exception as error:
                results.append({'experiment': tag, 'batch': batch, 'passed': False, 'error': f'{type(error).__name__}: {error}'})
                print(f'{tag} batch={batch} FAILED: {error}', flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            write_json(root / 'benchmarks.json', results)
    if not all(r['passed'] for r in results):
        raise SystemExit('Some smoke tests failed; see benchmarks.json')
    print(f'All {len(results)} CUDA smoke tests passed. No full training started.', flush=True)


if __name__ == '__main__':
    main()
