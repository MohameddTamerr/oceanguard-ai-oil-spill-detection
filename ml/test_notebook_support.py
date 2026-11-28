"""Notebook integration checks use temporary synthetic fixtures, never production results."""
import asyncio
import gc
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nbformat
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import CLASSES, COLORS, create_model, preprocess_image
from notebook_support import (directories, prepare_context, export_checkpoint, load_saved_model,
                              predict_image, run_or_reuse, evaluate_saved, training_figures,
                              metric_figures, comparison_table, failure_figures, experiment_args,
                              select_by_validation, _failure_rates)


class NotebookTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_notebook_schema_and_training_switch(self):
        import ast
        root = Path(__file__).resolve().parents[1] / 'notebooks'
        names = ('OceanGuard_AI_Explainable_Notebook.ipynb', 'OceanGuard_AI_PyTorch_Full_GPU.ipynb',
                 'OceanGuard_AI_Keras.ipynb')
        for name in names:
            with self.subTest(notebook=name):
                notebook = nbformat.read(root / name, as_version=4)
                nbformat.validate(notebook)
                code = [cell for cell in notebook.cells if cell.cell_type == 'code']
                for cell in code:
                    ast.parse(cell.source)
                if 'PyTorch' in name or 'Explainable' in name:
                    source = '\n'.join(cell.source for cell in code)
                    for option in ('RUN_ORIGINAL_TRAINING', 'RUN_HE_XAVIER_STUDY',
                                   'RUN_FINAL_TEST', 'EXPORT_WEBSITE_MODELS'):
                        self.assertIn(f'{option} = False', source)

    def test_all_experiment_arguments_and_disabled_training(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = directories(directory)
            context = {'paths': paths}
            for tag, expected in {'U1': ('unet', 'ce'), 'U2': ('unet', 'ce_dice'), 'D1': ('deeplab', 'ce'), 'D2': ('deeplab', 'ce_dice')}.items():
                from train import EXPERIMENTS
                self.assertEqual(EXPERIMENTS[tag], expected)
                args = experiment_args(directory, {'epochs': 25, 'batch': 2, 'accumulate': 4, 'size': 256}, tag)
                self.assertTrue(args.defer_test)
                self.assertTrue(args.progress)
                self.assertEqual(args.experiments, [tag])
                with patch('notebook_support.run_experiment', side_effect=AssertionError('Training must remain disabled')):
                    state = run_or_reuse(tag, context, {}, allow_training=False)
                self.assertEqual(state['status'], 'not_trained')
            self.assertFalse(list(paths['models'].glob('*.pth')))

    def test_both_architectures_export_load_predict_and_api(self):
        from fastapi.testclient import TestClient
        import backend.main as api
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = root / 'saved_models'
            saved.mkdir()
            image_path = root / 'sar.png'
            Image.new('L', (23, 17), 80).save(image_path)
            for kind, tag, normalization in [('unet', 'U1', 'none'), ('deeplab', 'D1', 'imagenet')]:
                with self.subTest(kind=kind):
                    model = create_model(kind, pretrained=False).eval()
                    source = root / f'{tag}.pt'
                    # Deliberate schema fixture, not a trained production checkpoint or reported result.
                    torch.save({'model': kind, 'encoder': 'resnet34' if kind == 'deeplab' else None,
                                'size': 32, 'classes': CLASSES, 'normalization': normalization,
                                'state_dict': model.state_dict(), 'experiment': tag, 'epoch': 0,
                                'val': {'miou': 0.}, 'purpose': 'synthetic schema round-trip fixture'}, source)
                    destination = saved / f'{tag}_best.pth'
                    metadata = export_checkpoint(source, destination)
                    self.assertEqual(metadata['num_classes'], 5)
                    self.assertEqual(metadata['class_mapping']['3']['rgb'], [153, 76, 0])
                    self.assertIsNone(metadata['scheduler'])
                    with patch('notebook_support.create_model', wraps=create_model) as factory:
                        restored, metadata = load_saved_model(destination)
                        self.assertFalse(factory.call_args.kwargs['pretrained'])
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, restored.state_dict()[key])
                    predicted = predict_image(image_path, destination)
                    self.assertEqual(predicted.shape, (17, 23))
                    self.assertTrue(np.isin(predicted, range(5)).all())
                    with patch.object(api, 'ROOT', root / 'no_legacy_runs'), patch.object(api, 'SAVED_ROOT', saved), patch.dict('os.environ', {'INFERENCE_DEVICE': 'cpu'}):
                        api.CACHE.clear()
                        with TestClient(api.app) as client:
                            self.assertTrue(client.get('/api/health').json()['models'][tag])
                            response = client.post('/api/predict', data={'experiment': tag}, files={'file': ('sar.png', image_path.read_bytes(), 'image/png')})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(sum(response.json()['counts'].values()), 23 * 17)
                        api.CACHE.clear()
                    del model, restored
                    gc.collect()

    def test_failure_case_rates_do_not_invent_examples(self):
        truth = np.array([[0, 1, 2], [3, 0, 255]])
        rates = _failure_rates(truth, truth)
        self.assertEqual(rates['oil_vs_look_alike'], (0, 2))
        self.assertEqual(rates['missed_ships'], (0, 1))
        prediction = np.array([[0, 2, 1], [0, 0, 0]])
        rates = _failure_rates(truth, prediction)
        self.assertEqual(rates['oil_vs_look_alike'], (2, 2))
        self.assertEqual(rates['missed_ships'], (1, 1))

    def test_validation_selection_requires_comparable_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = directories(directory)
            config = {'fingerprint': 'fixture', 'split': {'train': ['a'], 'val': ['b']},
                      'seed': 42, 'size': 256, 'batch': 2, 'accumulate': 4, 'lr': 1e-4,
                      'amp': True, 'patience': 7, 'epochs': 25}
            # Selection-only schema fixtures stay in a temporary directory, not production outputs.
            torch.save({'best_val_miou': .1, 'training_config': config}, paths['models'] / 'U1_best.pth')
            other = {**config, 'split': {'train': ['b'], 'val': ['a']}}
            torch.save({'best_val_miou': .9, 'training_config': other}, paths['models'] / 'U2_best.pth')
            self.assertIsNone(select_by_validation(directory))
            torch.save({'best_val_miou': .9, 'training_config': config}, paths['models'] / 'U2_best.pth')
            self.assertEqual(select_by_validation(directory), 'U2')

    def test_tiny_fixture_training_export_evaluation_and_plots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for part, count in [('train', 8), ('test', 2)]:
                for folder in ('images', 'labels'):
                    (root / 'data' / part / folder).mkdir(parents=True)
                for i in range(count):
                    color = (i * 15 + (130 if part == 'test' else 0), 40, 90)
                    Image.new('RGB', (32, 32), color).save(root / 'data' / part / f'images/{i}.png')
                    Image.new('RGB', (32, 32), tuple(COLORS[i % 5])).save(root / 'data' / part / f'labels/{i}.png')
            context = prepare_context(root, val_fraction=.25)
            settings = {'size': 32, 'batch': 2, 'accumulate': 2, 'epochs': 1, 'patience': 2, 'amp': False, 'device': 'cpu', 'seed': 42, 'workers': 0, 'lr': 1e-4}
            state = run_or_reuse('U1', context, settings, allow_training=True)
            self.assertEqual(state['status'], 'trained')
            self.assertFalse(state['result']['test_evaluated'])
            path = root / 'saved_models/U1_best.pth'
            self.assertTrue(path.exists())
            with patch('notebook_support.run_experiment', side_effect=AssertionError('Existing models must be reused')):
                self.assertEqual(run_or_reuse('U1', context, settings, allow_training=True)['status'], 'reused')
            record = evaluate_saved('U1', context, device='cpu', batch_size=2, amp=False, progress=False)
            self.assertEqual(sum(map(sum, record['test']['confusion_matrix'])), 2048)
            self.assertEqual(record, evaluate_saved('U1', context, device='cpu', batch_size=2, amp=False, progress=False))
            table = comparison_table(root)
            self.assertEqual(table.iloc[0]['Experiment'], 'U1')
            self.assertTrue(table.iloc[0]['Selected by validation'])
            self.assertIsNotNone(table.iloc[0]['Training Time (s)'])
            figures = training_figures(root, 'U1') + metric_figures(root, record) + failure_figures(root, context, record)
            self.assertGreaterEqual(len(figures), 8)
            for figure in figures:
                figure.canvas.draw()
                plt.close(figure)
            self.assertTrue((root / 'results/metrics/U1_confusion_matrix.png').exists())
            self.assertTrue((root / 'results/comparison.csv').exists())


if __name__ == '__main__':
    unittest.main()
