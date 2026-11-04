# OceanGuard AI — Oil Spill Detection

Local Streamlit application for the OceanGuard project. It uses real PyTorch checkpoints and the exact five-class ordering: Sea surface (0), Oil spill (1), Look-alike (2), Ships (3), Land (4). The existing React and FastAPI apps remain separate.

The detection page uses a responsive two-column dashboard, with source image, prediction overlay, segmentation mask, class distribution and optional annotation-based IoU. `dashboard.py` renders the panels and `style.css` supplies the reference-inspired layout. The displayed and downloaded mask colors use the project's original palette, so they intentionally differ from the reference mockup. The controls can hide the mask, switch the display to an oil-only monochrome view or hide the legend; these display choices do not change class IDs or downloaded mask colors.

## Official test evaluation and training analysis

Choose **Model Evaluation** in the sidebar. The workspace includes a model evaluation, the two requested predefined comparisons, and training-history analysis. Choose a model in the sidebar for its detailed evaluation or history. **Compare Models** offers the predefined official-test comparisons and a separate uploaded-image comparison.

The application verifies the official `data/test/images` and `data/test/masks` (or `labels`) files by image/mask stem, image dimensions, palette and original `results_v2/audit/baseline_manifest.json` SHA256 entries. The verified dataset has 110 pairs. There are 337 pixels with unknown RGB colors; these are ignored, not remapped. If the dataset, a matching mask, or the original manifest is missing or changed, evaluation stops with a clear error.

All current evaluation scores aggregate a 5×5 confusion matrix against native-resolution masks. Scratch U-Net and original DeepLab models infer at 256×256 and restore their masks using nearest-neighbor interpolation. V2, V3 and the ensemble follow their documented native tile policies. They therefore share the same evaluation pixels but do not share identical input geometry, TTA or decision rules; interpret comparisons with these differences in mind. The official test set has been evaluated previously and is not an untouched holdout. Results must not be used to tune thresholds or select checkpoints.

The first evaluation of a model saves a fixed protocol, per-scene predicted class IDs, checksums, per-scene confusion matrices, elapsed inference times, and a complete summary in `results/oceanguard_evaluation/`. It resumes verified existing predictions and caches results by model, device, data, code and checkpoint identity. Evaluation never changes the original checkpoints or data. These files can require significant disk space. The comparison export includes model metrics, per-class IoU/Dice, full confusion matrices, and evaluated image counts; the image export is generated only from computed results. Missing evaluations are explicitly marked and can be run on demand. A separate GPU evaluation can be initiated from the project root using:

```powershell
.\.venv\Scripts\python.exe -m oilsight.evaluation --models U1 U2 D1 D2 V2_A V3 ENSEMBLE --device cuda
```

Visual failure examples are drawn from saved test predictions. The small-ship filter is an image-level proxy of at most 1,024 annotated ship pixels; it is not an individual vessel counter. Unknown ground-truth pixels are gray. Training curves are read from existing histories; V2/V3 training and validation use different image views, and an ensemble has no independent training history.

## Run on Windows

From the project root, with the existing CUDA-enabled virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r oilsight\requirements.txt
cd oilsight
..\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. Running from the `oilsight` folder loads its own `.streamlit/config.toml`. The model and source paths are resolved relative to the project root. If creating a new environment, install a compatible CUDA-enabled PyTorch build first; plain pip may choose a CPU-only build. Verify with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. CPU inference is supported but native tiled ensemble inference is substantially slower.

## Models

The registry in `registry.py` retains internal experiment identifiers and organizes descriptive labels into U-Net Models, DeepLabV3+ Models, Ensemble and Advanced Experiments. It includes the original assignment models, notebook runs, documented V2/V3 experiments, and the selected probability-averaging ensemble. No weight initialization or training runs in the app. Models are loaded strictly on demand, cached with a bounded Streamlit resource cache and shared safely via per-model locks. Cache signatures account for checkpoint/config file size and modification time; the ensemble additionally checks its bundle and plan SHA256.

- Original and notebook checkpoints: bilinear resize to 256×256, checkpoint normalization, then nearest-neighbor resize of predicted IDs to original dimensions. Scratch U-Net uses RGB/255; DeepLab uses ImageNet mean and standard deviation.
- V2_A: project V2 native 256-pixel patch inference and argmax.
- V3: project V3 native 256-pixel tiles, stride 128, oil threshold 0.30.
- Ensemble: native 256-pixel tiles, stride 64, horizontal flip TTA, 25% V2_A and 75% V3 probabilities, oil threshold 0.30 and validation-selected `holes8` postprocessing. CUDA uses the existing batch-16 AMP GPU-stitching engine; CPU uses the same policy with batch 2 and CPU stitching. Tiny numerical differences may occur across hardware and batch sizes.

LinkNet, PSPNet, DeepLabv2 and DeepLabv2 Multi-scale are intentionally unavailable: this project has neither compatible architecture adapters nor trained checkpoint metadata for them. To add one, implement and test an adapter in `inference.py`, register the architecture/checkpoint in `registry.py`, and document its class IDs, input scaling, channel order, normalization, resizing and decoder settings. A checkpoint filename alone is not enough to verify compatibility. Only load trusted project checkpoints.

## Images and evaluation

8-bit PNG, JPEG and TIFF, grayscale or RGB, are accepted. Grayscale values are replicated into RGB as during project training. Multipage TIFF uses the first frame; unsupported float, 16-bit, multiband or complex SAR TIFFs are rejected rather than silently clipped. Convert those with a documented domain-appropriate intensity scaling outside the app and understand that the checkpoints were trained on the dataset's 8-bit imagery. TIFF georeferencing is not used. The app limits images to 4 megapixels and uploads to 25 MB.

Mask downloads use the project's exact RGB palette. The overlay colors non-sea classes and preserves the source elsewhere; opacity is only a display setting. Oil coverage is a percentage of image pixels, not physical area. Processing time includes model forward passes and prediction/stitching/postprocessing, and excludes model loading, file decoding, downloads and display.

Compare models accepts a matching ground-truth mask with indexed IDs 0–4 or the exact dataset palette from `ml/core.py`. It rejects size mismatches and unknown colors. Image-specific IoU and mIoU are calculated only with a supplied annotation; absent classes with zero union are excluded from mIoU. Published scores on Model insights come from [Krestenitis et al. (2019), Table 4](https://www.mdpi.com/2072-4292/11/15/1762) and refer to the paper's models and evaluation, not the uploaded scene or these local checkpoints.

## Tests

```powershell
cd .. # if currently in oilsight
.\.venv\Scripts\python.exe -m unittest oilsight.test_inference -v
```

The application keeps uploads in the active Streamlit session and does not intentionally persist them to project files. Streamlit runs a local server by default; review network settings before exposing it beyond your machine.
