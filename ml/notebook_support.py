"""Notebook adapters around OceanGuard's tested data, training, and metric functions.

Training is opt-in. Missing checkpoints never become fabricated model results.
"""
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from core import CLASSES, COLORS, DEEPLAB_CONFIG, SARSet, create_model, mask_directory, paired_files, preprocess_image, rgb_to_ids
from train import EXPERIMENTS, atomic_save, device_info, make_split, parser, phase, run_experiment, write_json
from validate_data import audit

TAGS = tuple(EXPERIMENTS)


def directories(root):
    root = Path(root).resolve()
    paths = {'root': root, 'models': root / 'saved_models', 'results': root / 'results',
             'curves': root / 'results/training_curves', 'metrics': root / 'results/metrics',
             'predictions': root / 'results/predictions', 'runs': root / 'runs'}
    for key, path in paths.items():
        if key != 'root':
            path.mkdir(parents=True, exist_ok=True)
    return paths


def prepare_context(root, seed=42, val_fraction=.15, *, data_root=None):
    paths = directories(root)
    data = Path(data_root).resolve() if data_root is not None else paths['root'] / 'data'
    report = audit(data)
    write_json(paths['metrics'] / 'dataset_audit.json', report)
    if report['cross_split_duplicates']:
        raise ValueError('Train/test image overlap detected. See results/metrics/dataset_audit.json')
    if any(Path(row['file']).is_relative_to(data / 'train') for row in report['invalid_masks']):
        raise ValueError('Unknown training labels must be corrected before training')
    names = {part: [im.name for im, mask in paired_files(data / part / 'images', mask_directory(data / part))] for part in ('train', 'test')}
    split = make_split(report['train_groups'], seed, val_fraction)
    write_json(paths['metrics'] / 'split.json', split)
    return {'paths': paths, 'data': data, 'audit': report, 'names': names, 'split': split}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest()


def export_checkpoint(source, destination, training_config=None):
    """Export a real selected best checkpoint with a self-contained inference schema."""
    source, destination = Path(source), Path(destination)
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    kind = checkpoint['model']
    if kind not in ('unet', 'deeplab') or checkpoint.get('classes', CLASSES) != CLASSES:
        raise ValueError('Checkpoint architecture/class mapping is incompatible with this project')
    val = checkpoint.get('val', {})
    best_miou = checkpoint.get('best_val_miou', val.get('miou'))
    epoch = checkpoint.get('best_epoch', checkpoint.get('epoch'))
    if best_miou is None or epoch is None:
        raise ValueError('Cannot invent missing best epoch or validation mIoU for checkpoint export')
    config = dict(checkpoint.get('training_config', training_config or {}))
    state_path = source.parent / 'last.pt'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        config = {**config, **state.get('config', {})}
        del state
    normalization = checkpoint.get('normalization', 'none')
    model_config = checkpoint.get('model_config') or (dict(DEEPLAB_CONFIG) if kind == 'deeplab' else {'in_channels': 3, 'classes': 5})
    root = destination.parent.parent
    exported = {**checkpoint, 'schema_version': 1,
                'architecture': 'DeepLabV3Plus' if kind == 'deeplab' else 'UNet',
                'model_config': model_config, 'num_classes': 5,
                'encoder': checkpoint.get('encoder') or ('resnet34' if kind == 'deeplab' else None),
                'best_epoch': int(epoch), 'best_val_miou': float(best_miou),
                'class_mapping': {str(i): {'name': name, 'rgb': COLORS[i].tolist()} for i, name in enumerate(CLASSES)},
                'preprocessing': {'size': int(checkpoint['size']), 'normalization': normalization,
                                  'image_resize': 'bilinear', 'mask_resize': 'nearest', 'input_channels': 3,
                                  'mean': [.485, .456, .406] if normalization == 'imagenet' else [0., 0., 0.],
                                  'std': [.229, .224, .225] if normalization == 'imagenet' else [1., 1., 1.]},
                'training_config': config, 'torch_version': str(torch.__version__),
                'training_state_path': str(state_path.relative_to(root)) if state_path.is_relative_to(root) else str(state_path),
                'scheduler': None, 'scheduler_note': 'Constant learning rate; no LR scheduler is used.',
                'source_checkpoint_sha256': _sha256(source)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(exported, destination)
    return {k: v for k, v in exported.items() if k != 'state_dict'}


def load_saved_model(model_path, device='cpu'):
    """Reconstruct without downloading ImageNet weights or executing any training."""
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    metadata = torch.load(model_path, map_location='cpu', weights_only=True)
    model = create_model(metadata['model'], pretrained=False, encoder=metadata.get('encoder') or 'resnet34', model_config=metadata.get('model_config'))
    model.load_state_dict(metadata.pop('state_dict'), strict=True)
    model.to(device).eval()
    return model, metadata


def predict_image(image_path, model_path, device='cpu'):
    """Return uint8 class IDs (H_original, W_original), with values 0..4."""
    model, metadata = load_saved_model(model_path, device)
    try:
        with Image.open(image_path) as source:
            image = source.convert('RGB')
        original_size = image.size
        resized = image.resize((metadata['size'], metadata['size']), Image.Resampling.BILINEAR)
        tensor = preprocess_image(resized, metadata.get('normalization', 'none')).unsqueeze(0).to(device)
        with torch.inference_mode():
            ids = model(tensor).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return np.asarray(Image.fromarray(ids).resize(original_size, Image.Resampling.NEAREST))
    finally:
        del model
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()


def experiment_args(root, settings, tag, *, data_root=None):
    data = Path(data_root) if data_root is not None else Path(root) / 'data'
    args = parser().parse_args(['--data', str(data), '--out', str(Path(root) / 'runs'), '--experiments', tag])
    for name, value in settings.items():
        if not hasattr(args, name):
            raise ValueError(f'Unknown training setting: {name}')
        setattr(args, name, value)
    args.progress, args.defer_test = True, True
    return args


def run_or_reuse(tag, context, settings, allow_training=False, resume=False):
    """Reuse real weights first; training only happens when explicitly enabled."""
    if tag not in EXPERIMENTS:
        raise ValueError(tag)
    paths = context['paths']
    saved = paths['models'] / f'{tag}_best.pth'
    source = paths['runs'] / tag / 'best.pt'
    if saved.exists() and not (allow_training and resume):
        print(f'{tag}: reusing {saved.name}; no retraining')
        return {'experiment': tag, 'status': 'reused', 'checkpoint': str(saved)}
    if source.exists() and not (allow_training and resume):
        export_checkpoint(source, saved)
        print(f'{tag}: exported existing real best checkpoint; no retraining')
        return {'experiment': tag, 'status': 'exported_existing', 'checkpoint': str(saved)}
    if not allow_training:
        print(f'{tag}: no trained checkpoint. Training disabled; result cells will show missing values.')
        return {'experiment': tag, 'status': 'not_trained', 'checkpoint': None}
    args = experiment_args(paths['root'], settings, tag, data_root=context['data'])
    args.resume = resume
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; do not silently run full training on CPU')
    split_path = paths['runs'] / 'split.json'
    if split_path.exists() and json.loads(split_path.read_text()) != context['split']:
        raise ValueError('Existing runs/split.json differs; preserve it and use a separate output directory')
    write_json(split_path, context['split'])
    write_json(paths['metrics'] / f'{tag}_configuration.json', {**settings, 'seed': args.seed, 'experiment': tag, 'dataset_fingerprint': context['audit']['fingerprint']})
    write_json(paths['metrics'] / 'environment.json', device_info(device))
    try:
        result = run_experiment(args, tag, context['names'], context['split'], device, context['audit']['fingerprint'])
        export_checkpoint(source, saved, settings)
        return {'experiment': tag, 'status': 'trained', 'checkpoint': str(saved), 'result': result}
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('CUDA OOM: last completed epoch is retained. Close other GPU apps. Use batch=1, accumulation=8 for a fresh run; do not silently change a controlled experiment.') from error
    finally:
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def available_models(root):
    paths = directories(root)
    return {tag: paths['models'] / f'{tag}_best.pth' for tag in TAGS if (paths['models'] / f'{tag}_best.pth').exists()}


def select_by_validation(root):
    candidates = []
    signatures = []
    for tag, path in available_models(root).items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('best_val_miou') is not None:
            candidates.append((tag, float(checkpoint['best_val_miou'])))
            config = checkpoint.get('training_config', {})
            signature = {key: config.get(key) for key in ('fingerprint', 'split', 'seed', 'size', 'batch', 'accumulate', 'lr', 'amp', 'patience')}
            signature['max_epochs'] = checkpoint.get('training_plan', {}).get('max_epochs', config.get('epochs'))
            signatures.append(signature)
        del checkpoint
    if len(signatures) > 1 and (any(value is None for row in signatures for value in row.values()) or any(row != signatures[0] for row in signatures[1:])):
        print('Comparison warning: checkpoint splits/settings differ or are undocumented; no validation winner is highlighted.')
        return None
    return max(candidates, key=lambda row: row[1])[0] if candidates else None


def _failure_rates(truth, predicted):
    valid = truth != 255
    oil = ((truth == 1) | (truth == 2)) & valid
    ships = truth == 3
    boundary = np.zeros_like(valid)
    difference = (truth[1:] != truth[:-1]) & valid[1:] & valid[:-1]
    boundary[1:] |= difference
    boundary[:-1] |= difference
    difference = (truth[:, 1:] != truth[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    boundary[:, 1:] |= difference
    boundary[:, :-1] |= difference
    return {'oil_vs_look_alike': (int((((truth == 1) & (predicted == 2)) | ((truth == 2) & (predicted == 1))).sum()), int(oil.sum())),
            'missed_ships': (int((ships & (predicted != 3)).sum()), int(ships.sum())),
            'boundary_errors': (int((boundary & (predicted != truth)).sum()), int(boundary.sum()))}


def evaluate_saved(tag, context, device='cuda', batch_size=2, amp=True, progress=True):
    paths = context['paths']
    model_path = paths['models'] / f'{tag}_best.pth'
    if not model_path.exists():
        return None
    target = paths['metrics'] / f'{tag}_metrics.json'
    checksum = _sha256(model_path)
    evaluation_config = {'batch_size': batch_size, 'amp': bool(amp and torch.device(device).type == 'cuda'), 'device_type': torch.device(device).type}
    history_path = paths['runs'] / tag / 'history.json'
    history_checksum = _sha256(history_path) if history_path.exists() else None
    if target.exists():
        prior = json.loads(target.read_text())
        if (prior.get('checkpoint_sha256') == checksum and prior.get('dataset_fingerprint') == context['audit']['fingerprint']
                and prior.get('evaluation_config') == evaluation_config and prior.get('history_sha256') == history_checksum):
            print(f'{tag}: reusing matching final test evaluation')
            return prior
    model, metadata = load_saved_model(model_path, device)
    try:
        fingerprint = metadata.get('training_config', {}).get('fingerprint')
        if fingerprint and fingerprint != context['audit']['fingerprint']:
            raise ValueError('Checkpoint training dataset differs from the current audited dataset')
        dataset = SARSet(context['data'] / 'test/images', mask_directory(context['data'] / 'test'), context['names']['test'], metadata['size'], normalization=metadata.get('normalization', 'none'), ignore_unknown=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.device(device).type == 'cuda')
        worst, offset = {}, 0
        def inspect_batch(logits, labels):
            nonlocal offset
            predictions = logits.argmax(1).cpu().numpy()
            for truth, predicted in zip(labels.cpu().numpy(), predictions):
                name = dataset.names[offset]
                offset += 1
                for problem, (errors, population) in _failure_rates(truth, predicted).items():
                    if population and errors and errors / population > worst.get(problem, {}).get('error_fraction', -1):
                        worst[problem] = {'filename': name, 'error_fraction': errors / population, 'error_pixels': errors, 'eligible_pixels': population}
        metrics = phase(model, loader, torch.device(device), EXPERIMENTS[tag][1], amp=amp and torch.device(device).type == 'cuda', progress=progress, description=f'{tag} held-out test', on_batch=inspect_batch)
        history_path = paths['runs'] / tag / 'history.json'
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        training_seconds = sum(row['train']['seconds'] + row['val']['seconds'] for row in history) if history else None
        result = {'experiment': tag, 'best_epoch': metadata['best_epoch'], 'best_val_miou': metadata['best_val_miou'],
                  'test': metrics, 'training_seconds': training_seconds,
                  'training_time_definition': 'Sum of measured train + validation phase wall times; excludes checkpoint/plot writes',
                  'checkpoint_sha256': checksum, 'dataset_fingerprint': context['audit']['fingerprint'],
                  'evaluation_config': evaluation_config, 'history_sha256': history_checksum,
                  'test_resolution': [metadata['size'], metadata['size']], 'test_unknown_policy': 'ignore_255',
                  'failure_cases': worst, 'failure_case_note': 'Worst observed rates among eligible test images, not prevalence estimates; no such error is claimed when no eligible failure exists.'}
        write_json(target, result)
        return result
    finally:
        del model
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()


def training_figures(root, tag):
    """Plot measured history only; return an empty list before training."""
    import matplotlib.pyplot as plt
    paths = directories(root)
    path = paths['runs'] / tag / 'history.json'
    if not path.exists():
        return []
    history = json.loads(path.read_text())
    if not history:
        return []
    write_json(paths['metrics'] / f'{tag}_history.json', history)
    figures = []
    for key, label in [('loss', 'Loss'), ('miou', 'Mean IoU'), ('mean_dice', 'Mean Dice / F1'), ('accuracy', 'Pixel accuracy')]:
        fig, ax = plt.subplots(figsize=(7, 3.6), layout='constrained')
        for part, color, style in [('train', '#2166ac', '-'), ('val', '#c76b13', '--')]:
            ax.plot([r['epoch'] for r in history], [r[part][key] for r in history], color=color, linestyle=style, label='Training' if part == 'train' else 'Validation')
        ax.set(title=f'{tag} — {label} by epoch', xlabel='Epoch', ylabel=label)
        ax.legend()
        ax.grid(alpha=.2)
        if key != 'loss':
            ax.set_ylim(0, 1)
        fig.savefig(paths['curves'] / f'{tag}_{key}.png', dpi=150)
        figures.append(fig)
    return figures


def metric_figures(root, record):
    import matplotlib.pyplot as plt
    paths = directories(root)
    tag = record['experiment']
    figures = []
    labels = ['Sea surface', 'Oil spill', 'Look-alike', 'Ships', 'Land']
    for key, title in [('iou', 'IoU'), ('dice', 'Dice / F1')]:
        values = [np.nan if value is None else value for value in record['test'][key]]
        fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
        ax.barh(labels[::-1], values[::-1], color='#2166ac')
        for i, value in enumerate(values[::-1]):
            ax.text(min(value + .02, .95) if np.isfinite(value) else .02, i, f'{value:.3f}' if np.isfinite(value) else 'Absent / undefined', va='center', fontsize=9)
        ax.set(title=f'{tag} — held-out test per-class {title}', xlabel=title, xlim=(0, 1), ylim=(-.6, 4.6))
        fig.savefig(paths['metrics'] / f'{tag}_per_class_{key}.png', dpi=150)
        figures.append(fig)
    matrix = np.asarray(record['test']['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(7, 5.5), layout='constrained')
    image = ax.imshow(matrix, cmap='Blues', vmin=0)
    ticks = ['Sea\nsurface', 'Oil spill', 'Look-alike', 'Ships', 'Land']
    ax.set(xticks=range(5), yticks=range(5), xticklabels=ticks, yticklabels=ticks,
           xlabel='Predicted class', ylabel='Ground-truth class', title=f'{tag} — test confusion matrix (pixels)')
    for y in range(5):
        for x in range(5):
            ax.text(x, y, f'{matrix[y, x]:,}', ha='center', va='center', fontsize=8, color='white' if matrix[y, x] > matrix.max() / 2 else '#222222')
    fig.colorbar(image, ax=ax, label='Pixel count', shrink=.8)
    fig.savefig(paths['metrics'] / f'{tag}_confusion_matrix.png', dpi=150)
    figures.append(fig)
    return figures


def comparison_table(root):
    import pandas as pd
    paths = directories(root)
    rows = []
    winner = select_by_validation(root)
    for tag, model_path in available_models(root).items():
        path = paths['metrics'] / f'{tag}_metrics.json'
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record.get('checkpoint_sha256') != _sha256(model_path):
            continue
        rows.append({'Experiment': tag, 'Best Epoch': record['best_epoch'], 'Val mIoU': record['best_val_miou'],
                     'Test mIoU': record['test']['miou'], 'Oil IoU': record['test']['iou'][1],
                     'Ship IoU': record['test']['iou'][3], 'Training Time (s)': record.get('training_seconds'),
                     'Selected by validation': tag == winner})
    columns = ['Experiment', 'Best Epoch', 'Val mIoU', 'Test mIoU', 'Oil IoU', 'Ship IoU', 'Training Time (s)', 'Selected by validation']
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(paths['results'] / 'comparison.csv', index=False)
    return table


def mask_rgb(ids):
    ids = np.asarray(ids)
    rgb = np.full((*ids.shape, 3), 140, dtype=np.uint8)
    valid = (ids >= 0) & (ids < 5)
    rgb[valid] = COLORS[ids[valid].astype(int)]
    return rgb


def prediction_figure(image_path, model_path, mask_path=None, destination=None, device='cpu', title=None):
    import matplotlib.pyplot as plt
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    predicted = predict_image(image_path, model_path, device=device)
    columns = 4 if mask_path else 2
    fig, axes = plt.subplots(1, columns, figsize=(13, 3.5) if mask_path else (8, 3.5), layout='constrained')
    axes[0].imshow(image)
    axes[0].set_title('SAR image (RGB-converted)')
    if mask_path:
        with Image.open(mask_path) as source:
            truth = rgb_to_ids(source, ignore_unknown=True)
        axes[1].imshow(mask_rgb(truth))
        axes[1].set_title('Ground truth; gray = ignored')
        axes[2].imshow(mask_rgb(predicted))
        axes[2].set_title('Prediction (nearest-neighbor restored)')
        errors = (truth != 255) & (truth != predicted)
        overlay = np.asarray(image).copy()
        overlay[errors] = (.4 * overlay[errors] + .6 * np.array([220, 40, 160])).astype(np.uint8)
        axes[3].imshow(overlay)
        axes[3].set_title('Valid-pixel errors in magenta')
    else:
        axes[1].imshow(mask_rgb(predicted))
        axes[1].set_title('Predicted class mask')
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(title or Path(image_path).name, fontsize=12)
    if destination:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=150)
        Image.fromarray(predicted).save(destination.with_name(destination.stem + '_class_ids.png'))
        Image.fromarray(mask_rgb(predicted)).save(destination.with_name(destination.stem + '_color_mask.png'))
    return fig


def failure_figures(root, context, record, device='cpu'):
    paths = directories(root)
    tag = record['experiment']
    pairs = {im.name: (im, mask) for im, mask in paired_files(context['data'] / 'test/images', mask_directory(context['data'] / 'test'))}
    cases = [('fixed_example', context['names']['test'][0])]
    cases.extend((problem, case['filename']) for problem, case in record.get('failure_cases', {}).items())
    figures = []
    for problem, name in cases:
        image_path, mask_path = pairs[name]
        figure = prediction_figure(image_path, paths['models'] / f'{tag}_best.pth', mask_path,
                                   paths['predictions'] / f'{tag}_{problem}_{Path(name).stem}.png', device,
                                   title=f'{tag} | {problem.replace("_", " ")} | {name}')
        figures.append(figure)
    return figures
