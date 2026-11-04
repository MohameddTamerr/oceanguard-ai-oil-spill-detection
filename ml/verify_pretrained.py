"""Verify every loaded encoder tensor against the actual pretrained source artifact."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
import segmentation_models_pytorch.encoders as encoders
from core import create_model


def main():
    torch.set_num_threads(4)
    source = {}
    original_file, original_url = encoders.load_file, encoders.load_url
    def capture_file(path, **kwargs):
        state = original_file(path, **kwargs)
        source.update(state=state, artifact=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        return state
    def capture_url(url, **kwargs):
        state = original_url(url, **kwargs)
        source.update(state=state, artifact=url)
        return state
    with patch.object(encoders, 'load_file', side_effect=capture_file), patch.object(encoders, 'load_url', side_effect=capture_url):
        model = create_model('deeplab', pretrained=True)
    actual = model.encoder.state_dict()
    missing = [key for key in actual if key not in source.get('state', {})]
    mismatched = [key for key, value in actual.items() if key in source.get('state', {}) and not torch.equal(value.cpu(), source['state'][key].cpu())]
    # Older ImageNet artifacts omit BatchNorm counters; PyTorch initializes these to zero.
    allowed_missing = [key for key in missing if key.endswith('num_batches_tracked') and actual[key].item() == 0]
    if not source or mismatched or set(missing) != set(allowed_missing):
        raise RuntimeError(f'Encoder differs from pretrained source: mismatched={mismatched}, missing={missing}')
    result = {'encoder': 'resnet34', 'weights': 'imagenet', 'artifact': source['artifact'],
              'artifact_sha256': source.get('sha256'), 'tensors_compared': len(actual) - len(missing), 'default_zero_batchnorm_counters': allowed_missing, 'all_equal': True,
              'parameters': sum(p.numel() for p in model.parameters())}
    Path('reports').mkdir(exist_ok=True)
    Path('reports/pretrained_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
