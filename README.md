# OceanGuard AI

Oil-spill semantic segmentation for 8-bit SAR imagery. The Streamlit app embeds the OceanGuard interface and runs the U1, U2, D1, D2 and improved V3 PyTorch models.

![Example prediction](docs/demo-output.png)

The demo shows a prediction for a dataset test image, not a ground-truth mask. Predictions can contain false positives and should be reviewed against annotations.

## Model performance

The five models segment synthetic aperture radar (SAR) imagery into sea, oil spill, look-alike, ship, and land. The four baseline models predict on a 256 × 256 grid, then resize their masks to the original image dimensions using nearest-neighbor interpolation. V3 uses overlapping 256 × 256 tiles at native resolution with a 128-pixel stride and a 0.30 oil probability threshold. [Model registry](oilsight/registry.py) · [Inference code](oilsight/inference.py)

### Test-set results

The evaluation ran the five published checkpoints on CUDA against all 110 test image–mask pairs from the Oil Spill dataset. The local test files were checked byte for byte against the downloaded archive. Scores were calculated from one confusion matrix per model across all valid pixels at the original mask resolution. The 337 pixels with unrecognized mask colors were excluded. These results come from rerunning inference on a previously evaluated test split. [Dataset](https://www.kaggle.com/datasets/nabilsherif/oil-spill/data) · [Metric implementation](oilsight/evaluation.py)

| Model | Training setup | Pixel accuracy | mIoU | Oil IoU |
| --- | --- | ---: | ---: | ---: |
| U1 | U-Net from scratch, cross-entropy | 92.98% | 40.87% | 20.22% |
| U2 | U-Net from scratch, cross-entropy + Dice | 91.69% | 44.20% | 28.56% |
| D1 | DeepLabV3+ with ImageNet-pretrained ResNet34, cross-entropy | 92.79% | 44.76% | 25.80% |
| D2 | DeepLabV3+ with ImageNet-pretrained ResNet34, cross-entropy + Dice | 91.82% | 49.10% | 31.95% |
| V3 | DeepLabV3+ with oil-focused fine-tuning from V2_A | **93.46%** | **62.65%** | **44.26%** |

Pixel accuracy is the percentage of valid pixels assigned the correct class. Mean intersection over union (mIoU) averages the five class IoUs equally. Sea accounts for 90.52% of the labeled test pixels, so mIoU and oil IoU help show how the models handle smaller classes.

## Project Team Members

Suggested division of responsibilities for the OceanGuard project:

| Avatar | Name | GitHub Profile | Role / Contributions |
| --- | --- | --- | --- |
| <img src="https://github.com/MohameddTamerr.png?size=96" width="48" alt="Mohamed Tamer" /> | **Mohamed Tamer** | [@MohameddTamerr](https://github.com/MohameddTamerr) | Project architecture, Streamlit integration, interface and deployment. |
| <img src="https://github.com/mennaaadell.png?size=96" width="48" alt="Menna Allah Mohamed" /> | **Menna Allah Mohamed** | [@mennaaadell](https://github.com/mennaaadell) | U-Net and DeepLabV3+ model training, experiment configuration and checkpoint management. |
| <img src="https://github.com/FaridaObied.png?size=96" width="48" alt="Farida Sherif" /> | **Farida Sherif** | [@FaridaObied](https://github.com/FaridaObied) | SAR dataset preparation, mask encoding, preprocessing and data validation. |
| <img src="https://github.com/ahmedramy10.png?size=96" width="48" alt="Ahmed Ramy" /> | **Ahmed Ramy** | [@ahmedramy10](https://github.com/ahmedramy10) | Segmentation inference, native-resolution tiling, prediction masks and overlay generation. |
| <img src="https://github.com/marwan-ragab.png?size=96" width="48" alt="Marwan Ragab" /> | **Marwan Ragab** | [@marwan-ragab](https://github.com/marwan-ragab) | Model comparison, IoU and Dice evaluation, error analysis and result visualization. |

## Run locally

```bash
pip install -r oilsight/requirements.txt
streamlit run oilsight/streamlit_app.py
```

Clone with Git LFS installed to obtain the model checkpoints (`git lfs pull`). CPU inference is supported; the V3 model uses native-resolution tiles and may take longer. Upload images in PNG, JPEG or 8-bit TIFF format. The app supports images up to 4 megapixels and files up to 15 MB.

## Streamlit Community Cloud

Select this repository and branch `main`, with `oilsight/streamlit_app.py` as the main file. The requirements file is in that directory. The app needs the Git LFS checkpoints; CPU and memory limits may affect startup and inference speed. Verify the deployed app with an image after deployment.

## Project layout

- `docs/OceanGuard_Project_Report.docx`: project methods, architecture diagrams and model comparison.
- `docs/results/`: saved evaluation tables for the app checkpoints, full PyTorch GPU run and Keras GPU run.
- `notebooks/`: PyTorch walkthrough, full GPU experiment notebook and Keras experiment notebook.
- `data/`: local dataset location.
- `backend/` and `frontend/`: standalone API and React frontend.
- `oilsight/streamlit_app.py`: Streamlit entry point and inference bridge.
- `frontend/src/streamlit-component.jsx`: interface source; `oilsight/streamlit-component.js` is the bundled component.
- `ml/`: model definitions and inference routines.
- `saved_models/` and `saved_models_v3/`: trained model checkpoints tracked by Git LFS.
- `docs/demo-output.png`: example prediction.

## Dataset and notebooks

Download the [Oil Spill dataset](https://www.kaggle.com/datasets/nabilsherif/oil-spill/data) and place the extracted split folders directly under `data/`. Each split needs an `images/` directory and a `labels/` or `masks/` directory. The app can predict on an uploaded image without the dataset.

Open notebooks from the project root or the `notebooks/` directory. Install the root requirements and Jupyter for the PyTorch notebooks. The full GPU notebook needs CUDA and keeps its generated files in `results_pytorch/full_gpu_training/`. The Keras notebook needs TensorFlow and Keras and writes real runs to `results_keras/`. Use the saved CSVs to review the recorded runs. The PyTorch notebooks keep training and test re-evaluation off by default.

This is a research prototype. Class proportions shown in the app are predictions, not accuracy scores.
