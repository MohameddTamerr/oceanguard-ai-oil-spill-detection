"""Strict full-resolution audit. Does not train or use test labels for selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from core import CLASSES, COLORS, mask_directory, paired_files, rgb_to_ids


def audit(root):
    root = Path(root)
    result = {'classes': CLASSES, 'rgb_colors': COLORS.tolist(), 'splits': {}, 'invalid_masks': []}
    seen = {}
    duplicates = []
    groups = {}
    fingerprint = hashlib.sha256()
    for split in ('train', 'test'):
        masks = mask_directory(root / split)
        pairs = paired_files(root / split / 'images', masks)
        if len(pairs) < (5 if split == 'train' else 1):
            raise ValueError(f'{split}: insufficient image/mask pairs')
        pixels = np.zeros(5, dtype=np.int64)
        per_image_pixels = {}
        dimensions = set()
        for index, (image_path, mask_path) in enumerate(pairs):
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size:
                    raise ValueError(f'Dimension mismatch: {image_path} {image.size}, {mask_path} {mask.size}')
                image_rgb = image.convert('RGB')
                digest = hashlib.sha256(str(image.size).encode() + image_rgb.tobytes()).hexdigest()
                try:
                    ids = rgb_to_ids(mask)
                except ValueError as error:
                    rgb = np.asarray(mask.convert('RGB'))
                    values, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
                    unknown = []
                    for value, count in zip(values, counts):
                        distances = np.linalg.norm(COLORS.astype(float) - value, axis=1)
                        if distances.min() > 0:
                            unknown.append({'rgb': value.tolist(), 'pixels': int(count), 'nearest_class': CLASSES[int(distances.argmin())], 'distance': float(distances.min())})
                    result['invalid_masks'].append({'file': str(mask_path), 'error': str(error), 'unknown_colors': unknown})
                    ids = rgb_to_ids(mask, ignore_unknown=True)
                label_digest = hashlib.sha256(mask_path.read_bytes()).hexdigest()
                counts_valid = np.bincount(ids[ids != 255], minlength=5)
                pixels += counts_valid
                per_image_pixels[image_path.name] = counts_valid.tolist()
                dimensions.add(image.size)
            if digest in seen:
                duplicates.append([seen[digest], str(image_path)])
            else:
                seen[digest] = str(image_path)
            groups.setdefault(digest, []).append({'split': split, 'name': image_path.name})
            fingerprint.update(f'{split}/{image_path.name}:{digest}:{label_digest}'.encode())
            if (index + 1) % 100 == 0:
                print(f'Audit {split}: {index + 1}/{len(pairs)}', flush=True)
        result['splits'][split] = {
            'pairs': len(pairs), 'mask_folder': masks.name,
            'per_image_class_pixels': per_image_pixels,
            'dimensions': sorted(dimensions), 'class_pixels': dict(zip(CLASSES, pixels.tolist())),
            'absent_classes': [CLASSES[i] for i in range(5) if pixels[i] == 0],
            'ignored_unknown_pixels': sum(v['pixels'] for row in result['invalid_masks'] if str(root / split) in row['file'] for v in row['unknown_colors']),
        }
    result['fingerprint'] = fingerprint.hexdigest()
    result['duplicate_images'] = duplicates
    result['train_groups'] = [[r['name'] for r in rows if r['split'] == 'train'] for rows in groups.values() if any(r['split'] == 'train' for r in rows)]
    result['cross_split_duplicates'] = [rows for rows in groups.values() if len({r['split'] for r in rows}) > 1]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', default='reports/dataset_audit.json')
    args = parser.parse_args()
    report = audit(args.data)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    print(f'Audit saved to {target}: {len(report["invalid_masks"])} masks with unknown labels, {len(report["duplicate_images"])} duplicate image pairs, {len(report["cross_split_duplicates"])} cross-split duplicate groups')
