"""Model catalogue. Entries without a verified adapter remain unavailable."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = 'https://www.mdpi.com/2072-4292/11/15/1762'


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str
    label: str
    checkpoint: str | None
    adapter: str | None
    description: str
    preprocessing: str

    @property
    def path(self):
        return ROOT / self.checkpoint if self.checkpoint else None

    @property
    def available(self):
        if not (self.adapter and self.path and self.path.is_file()): return False
        if self.adapter == 'ensemble':
            return all((ROOT / p).is_file() for p in ('results_fast/optimized_configuration.json','results_fast/plan.json'))
        return True

    @property
    def status(self):
        if self.available: return 'Checkpoint found'
        if not self.adapter: return 'No verified architecture adapter or checkpoint'
        if self.adapter == 'ensemble' and self.path.is_file():return 'Ensemble configuration or plan missing'
        return 'Checkpoint missing'


ARCHITECTURES = ['U-Net', 'LinkNet', 'PSPNet', 'DeepLabv2', 'DeepLabv2 Multi-scale', 'DeepLabv3+']
FAMILIES = ['U-Net Models', 'DeepLabV3+ Models', 'Ensemble', 'Advanced Experiments']
SPECS = [
    ModelSpec('U1','U-Net Models','U-Net — Cross-Entropy','saved_models/U1_best.pth','resize','Scratch U-Net · original coursework','256 × 256 resize · RGB / 255'),
    ModelSpec('U2','U-Net Models','U-Net — CE + Dice','saved_models/U2_best.pth','resize','Scratch U-Net · original coursework','256 × 256 resize · RGB / 255'),
    ModelSpec('HE_FULL','U-Net Models','U-Net — He Initialization','results/explainable_training/explainable_run_01/HE_FULL/best.pth','resize','Scratch U-Net · notebook experiment','256 × 256 resize · RGB / 255'),
    ModelSpec('XAVIER_FULL','U-Net Models','U-Net — Xavier Initialization','results/explainable_training/explainable_run_01/XAVIER_FULL/best.pth','resize','Scratch U-Net · notebook experiment','256 × 256 resize · RGB / 255'),
    ModelSpec('FRESH_U1','U-Net Models','U-Net — Additional Training Run','results/explainable_training/explainable_run_01/FRESH_U1/best.pth','resize','Scratch U-Net · notebook experiment','256 × 256 resize · RGB / 255'),
    ModelSpec('D1','DeepLabV3+ Models','DeepLabV3+ — Cross-Entropy','saved_models/D1_best.pth','resize','ResNet34 DeepLabV3+ · original coursework','256 × 256 resize · ImageNet'),
    ModelSpec('D2','DeepLabV3+ Models','DeepLabV3+ — CE + Dice','saved_models/D2_best.pth','resize','ResNet34 DeepLabV3+ · original coursework','256 × 256 resize · ImageNet'),
    ModelSpec('FINETUNED_D2','DeepLabV3+ Models','DeepLabV3+ — Fine-Tuned','results/explainable_training/explainable_run_01/FINETUNED_D2/best.pth','resize','Continued from the learned D2 checkpoint','256 × 256 resize · ImageNet'),
    ModelSpec('V2_A','DeepLabV3+ Models','DeepLabV3+ — Improved V2','saved_models_v2/V2_A_best.pth','v2','Patch geometry and class-aware sampling; D2 weights retained','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V3','DeepLabV3+ Models','DeepLabV3+ — Oil-Focused V3','saved_models_v3/V3_OIL_SELECTED.pth','v3','Oil-weighted loss; initialized from V2_A','Native 256 tiles · stride 128 · ImageNet · oil threshold 0.30'),
    ModelSpec('ENSEMBLE','Ensemble','Ensemble — Recommended','saved_models_inference/INFERENCE_SELECTED.pth','ensemble','25% V2_A + 75% V3 · validation-selected','Native tiles · ImageNet · flip TTA · oil threshold 0.30'),
    ModelSpec('V2_R','Advanced Experiments','DeepLabV3+ — Global Image Baseline','saved_models_v2/V2_R_best.pth','resize','D2 fine-tuning on globally resized images','256 × 256 resize · ImageNet'),
    ModelSpec('V2_P','Advanced Experiments','DeepLabV3+ — Patch Training','saved_models_v2/V2_P_best.pth','v2','D2 fine-tuning on patch geometry','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V2_B','Advanced Experiments','DeepLabV3+ — Weighted Loss','saved_models_v2/V2_B_best.pth','resize','Global geometry with weighted loss','256 × 256 resize · ImageNet'),
    ModelSpec('V2_C','Advanced Experiments','DeepLabV3+ — Sampling + Weighted Loss','saved_models_v2/V2_C_best.pth','v2','Patch, class-aware sampling and weighted loss','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V2_INIT_HE','Advanced Experiments','DeepLabV3+ — He Decoder Initialization','saved_models_v2/V2_INIT_HE_best.pth','v2','D2 encoder retained; decoder reset with He','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V2_INIT_XAVIER','Advanced Experiments','DeepLabV3+ — Xavier Decoder Initialization','saved_models_v2/V2_INIT_XAVIER_best.pth','v2','D2 encoder retained; decoder reset with Xavier','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V3_R','Advanced Experiments','DeepLabV3+ — Oil Reference Fine-Tuning','saved_models_v3/V3_R_best.pth','v3_raw','No oil-aware sampling; oil loss weight 1.0','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V3_S','Advanced Experiments','DeepLabV3+ — Oil-Aware Sampling','saved_models_v3/V3_S_best.pth','v3_raw','Oil-aware sampling; oil loss weight 1.0','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('V3_C','Advanced Experiments','DeepLabV3+ — Oil Sampling + Weighted Loss','saved_models_v3/V3_C_best.pth','v3_raw','Oil-aware sampling and oil loss weight 1.75','Native 256 tiles · ImageNet · argmax'),
    ModelSpec('LINKNET','Advanced Experiments','LinkNet',None,None,'Efficient encoder-decoder with residual skip connections.','Adapter and compatible weights required'),
    ModelSpec('PSPNET','Advanced Experiments','PSPNet',None,None,'Pyramid pooling adds image-level context.','Adapter and compatible weights required'),
    ModelSpec('DLV2','Advanced Experiments','DeepLabv2',None,None,'Atrous convolutions and spatial pyramid pooling.','Adapter and compatible weights required'),
    ModelSpec('DLV2MS','Advanced Experiments','DeepLabv2 Multi-scale',None,None,'DeepLabv2 with predictions from multiple image scales.','Adapter and compatible weights required'),
]
BY_KEY = {s.key:s for s in SPECS}

# Table 4, Krestenitis et al. (2019), reported benchmark percentages.
PUBLISHED = {
    'U-Net': (53.79, 64.97), 'LinkNet': (51.53, 64.79),
    'PSPNet': (40.10, 55.60), 'DeepLabv2': (25.57, 49.27),
    'DeepLabv2 Multi-scale': (49.53, 62.83), 'DeepLabv3+': (53.38, 65.06),
}
