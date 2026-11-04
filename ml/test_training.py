"""Regression tests: python -m unittest discover -s ml -p test_*.py -v."""
import copy
import asyncio
import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from core import COLORS, SARSet, UNet, rgb_to_ids, colorize, preprocess_image, mask_directory, paired_files, loss_for, confusion_update, scores
from train import make_split, phase, parser, run_experiment, seed_all
from validate_data import audit


class CoreTests(unittest.TestCase):
    def test_rgb_and_palette_roundtrip(self):
        ids = np.arange(5, dtype=np.uint8)[None, :]
        np.testing.assert_array_equal(rgb_to_ids(colorize(ids)), ids)
        indexed = Image.fromarray(ids, 'P')
        indexed.putpalette(COLORS.ravel().tolist() + [0] * (768 - 15))
        np.testing.assert_array_equal(rgb_to_ids(indexed), ids)
        np.testing.assert_array_equal(rgb_to_ids(Image.fromarray(ids)), ids)

    def test_unknown_colors_and_ids_rejected(self):
        with self.assertRaises(ValueError):
            rgb_to_ids(Image.new('RGB', (1, 1), (1, 2, 3)))
        with self.assertRaises(ValueError):
            rgb_to_ids(Image.fromarray(np.array([[255]], dtype=np.uint8)))

    def test_unknown_test_pixels_are_ignored(self):
        mask = Image.new('RGB', (2, 1))
        mask.putpixel((1, 0), (147, 103, 59))
        ids = rgb_to_ids(mask, ignore_unknown=True)
        np.testing.assert_array_equal(ids, [[0, 255]])
        labels = torch.from_numpy(ids).unsqueeze(0)
        logits = torch.randn(1, 5, 1, 2, requires_grad=True)
        for mode in ('ce', 'ce_dice'):
            full = loss_for(logits, labels, mode)
            cropped = loss_for(logits[..., :1], labels[..., :1], mode)
            torch.testing.assert_close(full, cropped)
        matrix = torch.zeros(5, 5, dtype=torch.long)
        confusion_update(matrix, logits, labels)
        self.assertEqual(matrix.sum().item(), 1)

    def test_imagenet_normalization(self):
        value = preprocess_image(Image.new('RGB', (1, 1)), 'imagenet')
        torch.testing.assert_close(value[:, 0, 0], torch.tensor([-.485/.229, -.456/.224, -.406/.225]))

    def test_metrics_and_absent_classes(self):
        matrix = torch.zeros(5, 5, dtype=torch.long)
        target = torch.tensor([[[0, 1], [1, 0]]])
        logits = torch.nn.functional.one_hot(target, 5).permute(0, 3, 1, 2).float()
        confusion_update(matrix, logits, target)
        result = scores(matrix)
        self.assertEqual(result['miou'], 1.)
        self.assertEqual(result['accuracy'], 1.)
        self.assertEqual(result['dice'][2:], [None] * 3)

    def test_losses_have_finite_gradients(self):
        for mode in ('ce', 'ce_dice'):
            logits = torch.randn(2, 5, 8, 8, requires_grad=True)
            loss = loss_for(logits, torch.randint(0, 5, (2, 8, 8)), mode)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_unet_shape(self):
        model = UNet().eval()
        with torch.no_grad():
            self.assertEqual(model(torch.randn(1, 3, 32, 32)).shape, (1, 5, 32, 32))

    def test_group_split_prevents_duplicate_leakage(self):
        groups = [['a', 'a_copy'], ['b'], ['c'], ['d']]
        split = make_split(groups, 42, .4)
        self.assertEqual(split, make_split(groups, 42, .4))
        self.assertFalse(set(split['train']) & set(split['val']))
        self.assertEqual('a' in split['train'], 'a_copy' in split['train'])

    def test_accumulation_handles_partial_group(self):
        seed_all(1)
        torch.set_num_threads(2)
        a = nn.Conv2d(3, 5, 1)
        b = copy.deepcopy(a)
        data = TensorDataset(torch.randn(5, 3, 8, 8), torch.randint(0, 5, (5, 8, 8)))
        for model, batch, accumulation in ((a, 2, 2), (b, 4, 1)):
            opt = torch.optim.SGD(model.parameters(), lr=.01)
            result = phase(model, DataLoader(data, batch_size=batch), torch.device('cpu'), 'ce', opt,
                           torch.amp.GradScaler('cuda', enabled=False), accumulation)
            self.assertEqual(result['optimizer_steps'], 2)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_optimizer_scaler_checkpoint_roundtrip(self):
        device = torch.device('cuda')
        model = nn.Conv2d(3, 5, 1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
        loader = DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.randint(0, 5, (2, 32, 32))), batch_size=2)
        phase(model, loader, device, 'ce_dice', optimizer, scaler, amp=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cuda.pt'
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict()}, path)
            loaded = torch.load(path, map_location='cpu', weights_only=False)
            restored = nn.Conv2d(3, 5, 1).to(device)
            restored.load_state_dict(loaded['model'])
            restored_optimizer = torch.optim.AdamW(restored.parameters(), foreach=False)
            restored_optimizer.load_state_dict(loaded['optimizer'])
            restored_scaler = torch.amp.GradScaler('cuda')
            restored_scaler.load_state_dict(loaded['scaler'])
            for state in restored_optimizer.state.values():
                self.assertEqual(state['exp_avg'].device.type, 'cuda')
            a = phase(model, loader, device, 'ce_dice', optimizer, scaler, amp=True)
            b = phase(restored, loader, device, 'ce_dice', restored_optimizer, restored_scaler, amp=True)
            self.assertEqual(a['optimizer_steps'], 1)
            self.assertEqual(b['optimizer_steps'], 1)
            for x, y in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(x, y)


class DatasetTests(unittest.TestCase):
    def test_labels_and_different_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'images').mkdir()
            (root / 'labels').mkdir()
            Image.new('RGB', (8, 8)).save(root / 'images/x.jpg')
            Image.new('RGB', (8, 8), (0, 255, 255)).save(root / 'labels/x.png')
            self.assertEqual(mask_directory(root).name, 'labels')
            x, y = SARSet(root / 'images', root / 'labels', ['x.jpg'], 32)[0]
            self.assertEqual(x.shape, (3, 32, 32))
            self.assertTrue((y == 1).all())
            Image.new('RGB', (8, 8)).save(root / 'images/missing.png')
            with self.assertRaises(ValueError):
                paired_files(root / 'images', root / 'labels')

    def test_validation_detects_test_overlap_and_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in [('train', 5), ('test', 1)]:
                (root / split / 'images').mkdir(parents=True)
                (root / split / 'masks').mkdir()
                for i in range(count):
                    Image.new('RGB', (8, 8), (i, i, i)).save(root / split / f'images/{i}.png')
                    Image.new('RGB', (8, 8)).save(root / split / f'masks/{i}.png')
            self.assertTrue(audit(root)['cross_split_duplicates'])
            Image.new('RGB', (9, 8)).save(root / 'test/masks/0.png')
            with self.assertRaises(ValueError):
                audit(root)

    def test_checkpoint_resume_and_plotting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for part in ('train', 'test'):
                for folder in ('images', 'masks'):
                    (root / 'data' / part / folder).mkdir(parents=True)
                for i in range(6 if part == 'train' else 2):
                    Image.new('RGB', (32, 32), (i * 20, 40, 80)).save(root / 'data' / part / f'images/{i}.png')
                    Image.new('RGB', (32, 32), tuple(COLORS[i % 5])).save(root / 'data' / part / f'masks/{i}.png')
            args = parser().parse_args(['--data', str(root / 'data'), '--out', str(root / 'run'), '--device', 'cpu', '--size', '32', '--epochs', '1'])
            names = {'train': [f'{i}.png' for i in range(6)], 'test': ['0.png', '1.png']}
            split = {'train': names['train'][:4], 'val': names['train'][4:], 'seed': 42}
            with patch('train.create_model', side_effect=lambda *a, **k: nn.Conv2d(3, 5, 1)):
                run_experiment(args, 'U1', names, split, torch.device('cpu'), 'test')
                self.assertTrue((root / 'run/U1/loss.png').exists())
                checkpoint = torch.load(root / 'run/U1/last.pt', weights_only=False)
                self.assertEqual(len(checkpoint['history']), 1)
                args.resume, args.epochs = True, 2
                resumed = run_experiment(args, 'U1', names, split, torch.device('cpu'), 'test')
                self.assertEqual(resumed['epochs_completed'], 2)
                args.resume = False
                args.out = str(root / 'uninterrupted')
                run_experiment(args, 'U1', names, split, torch.device('cpu'), 'test')
                a = torch.load(root / 'run/U1/last.pt', weights_only=False)
                b = torch.load(root / 'uninterrupted/U1/last.pt', weights_only=False)
                for key in a['state_dict']:
                    torch.testing.assert_close(a['state_dict'][key], b['state_dict'][key], rtol=0, atol=0)
                args.resume, args.batch = True, 1
                with self.assertRaisesRegex(ValueError, 'differs'):
                    run_experiment(args, 'U1', names, split, torch.device('cpu'), 'test')
                args.resume, args.batch, args.patience, args.epochs = False, 2, 1, 5
                args.out = str(root / 'early_stop')
                def stable_validation(*positional, **keywords):
                    result = phase(*positional, **keywords)
                    if len(positional) == 4:
                        result['miou'] = .5
                    return result
                with patch('train.phase', side_effect=stable_validation):
                    stopped = run_experiment(args, 'U1', names, split, torch.device('cpu'), 'test')
                self.assertTrue(stopped['early_stopped'])
                self.assertEqual(stopped['epochs_completed'], 2)
                self.assertEqual(torch.load(root / 'early_stop/U1/best.pt', weights_only=False)['epoch'], 1)
                self.assertEqual(len(torch.load(root / 'early_stop/U1/last.pt', weights_only=False)['history']), 2)


class BackendTests(unittest.TestCase):
    def test_checkpoint_normalization_and_inference_contract(self):
        import backend.main as api
        from fastapi import UploadFile, HTTPException
        with tempfile.TemporaryDirectory() as directory, patch.object(api, 'ROOT', Path(directory)), patch.object(api, 'SAVED_ROOT', Path(directory) / 'saved_models'), patch.dict('os.environ', {'INFERENCE_DEVICE': 'cpu'}):
            api.CACHE.clear()
            with self.assertRaises(HTTPException) as context:
                api.load('U1')
            self.assertEqual(context.exception.status_code, 503)
            folder = Path(directory) / 'U1'
            folder.mkdir()
            model = UNet()
            torch.save({'model': 'unet', 'state_dict': model.state_dict(), 'size': 32, 'normalization': 'imagenet'}, folder / 'best.pt')
            stream = io.BytesIO()
            Image.new('RGB', (40, 24)).save(stream, format='PNG')
            stream.seek(0)
            result = asyncio.run(api.predict(UploadFile(filename='synthetic.png', file=stream), 'U1'))
            self.assertEqual((result['width'], result['height']), (40, 24))
            self.assertEqual(sum(result['counts'].values()), 960)
            decoded = Image.open(io.BytesIO(base64.b64decode(result['mask'].split(',')[1])))
            self.assertEqual(decoded.size, (40, 24))
            self.assertEqual(next(api.CACHE['U1'][0].parameters()).device.type, 'cpu')
            api.CACHE.clear()


if __name__ == '__main__':
    unittest.main()
