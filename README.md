<p align="center">
  <img src="docs/images/banner.svg" alt="TTA-WBC: white blood cell classification across microscopes, on a microcontroller NPU" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/board-STM32N6570--DK-03234B" alt="Board: STM32N6570-DK">
  <img src="https://img.shields.io/badge/model-int8_MobileNetV2-2563EB" alt="Model: int8 MobileNetV2">
  <img src="https://img.shields.io/badge/NPU-11.94_ms_per_pass-0D9488" alt="NPU: 11.94 ms per pass">
  <img src="https://img.shields.io/badge/weights-2.36_MiB-475569" alt="Weights: 2.36 MiB">
  <img src="https://img.shields.io/badge/firmware-v20-475569" alt="Firmware v20">
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#dashboard">Dashboard</a> ·
  <a href="#try-the-model">Try the model</a> ·
  <a href="#run-it-on-the-board">Run it on the board</a> ·
  <a href="#limitations">Limitations</a>
</p>

A classifier trained on one microscope often fails on another, because the stain, camera and lighting all change. This project trains a five-class white blood cell model on one dataset, tests it on cells from other microscopes, and runs it on an **STM32N6570-DK** board. Test-time adaptation runs on the board too, with no labels and no weight updates.

<table>
  <tr>
    <td align="center"><h3>80.4 %</h3>accuracy on the board<br><sub>2,000 cells from an unseen microscope</sub></td>
    <td align="center"><h3>+3.2 points</h3>accuracy from adaptation<br><sub>77.2 % without it</sub></td>
    <td align="center"><h3>148.5 ms</h3>per cell, all on the board<br><sub>8 NPU passes plus adaptation</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/screen_live.jpg" alt="Live screen on the board: an eosinophil classified by Source at 99.4 % and by TTA8 + LAME at 100.0 %" width="80%"><br>
  <sub>The live screen on the board's 5-inch LCD, showing the last cell of the 2,000-cell run.</sub>
</p>

## Results

### On the board

One run of 2,000 PBC cells with firmware v20. The board computed both methods for every cell.

| Method | Accuracy | Macro-F1 | NPU time per cell |
|---|:---:|:---:|:---:|
| **Source** (one pass) | 77.20 % | 0.6726 | 11.94 ms |
| **TTA8 + LAME** (8 passes) | **80.40 %** | **0.6928** | 87.58 ms |

Times are medians. The full on-board time of 148.5 ms covers colour normalisation, 8 NPU passes, making the views, and LAME. The round trip from the laptop takes 228.9 ms. In all 2,000 cells, the USB reply matched the class the board computed for Source.

Source: [`dash_v20_2000.summary.json`](runs_wbc_board/dash_v20_2000.summary.json)

### Across microscopes

<p align="center">
  <img src="docs/images/cross_microscope.svg" alt="Macro-F1, mean of 3 seeds. PBC: basic training 0.280, robust training 0.695, with TTA8 + LAME 0.716. Matek: 0.434, 0.711, 0.720." width="90%">
</p>

Most of the improvement comes from **robust training**: strong augmentation, MixStyle and per-image colour normalisation. Adaptation adds a smaller gain on top. On PBC it helped on all three seeds, by 2.2 points on average, which is below the 3-point target set in advance. On Matek the average gain was 0.8 points, and one seed got worse.

These are float-model results from the training machine. Their log files are not in this repository.

<details>
<summary><b>Recall for each class</b></summary>
<br>

From an earlier 2,000-cell benchmark on the same cells, where the laptop did the colour normalisation and LAME. Overall accuracy was 77.05 % for Source and 80.30 % for TTA8 + LAME.

| Class | Cells | Source | TTA8 + LAME |
|---|:---:|:---:|:---:|
| Neutrophil | 643 | 86.9 % | 87.7 % |
| Lymphocyte | 260 | 100.0 % | 100.0 % |
| Monocyte | 277 | 67.1 % | 72.9 % |
| Eosinophil | 609 | 82.8 % | 91.3 % |
| Basophil | 211 | 15.2 % | 11.4 % |

Source: [`compare_2000.json`](runs_wbc_board/compare_2000.json)

</details>

## How it works

```mermaid
flowchart LR
    A["Cell image<br/>128 × 128 RGB"] -->|USB| B["Colour<br/>normalisation"]
    subgraph board ["STM32N6570-DK"]
        B --> C["8 flipped and<br/>rotated views"]
        C --> D["int8 MobileNetV2<br/>on the NPU"]
        D -->|first view| E["Source<br/>prediction"]
        D -->|all 8 views| F["Average<br/>(TTA8)"]
        F --> G["LAME<br/>over recent cells"]
        G --> H["Adapted<br/>prediction"]
    end
    E --> I["LCD dashboard"]
    H --> I
    style D fill:#2563EB,color:#fff,stroke:#1D4ED8
    style G fill:#0D9488,color:#fff,stroke:#0F766E
```

- **Source** is one pass of the network on the normalised cell.
- **TTA8** averages the predictions for the 8 flips and rotations of the cell.
- **LAME** adjusts each prediction using similar cells among the 64 before it. It changes only the output probabilities, never the network.

The NPU runs the network. The Cortex-M55 does the colour normalisation, views, LAME and drawing.

### Data

| Dataset | Role | Used for |
|---|---|---|
| Raabin-WBC | Training microscopes | Training and choosing checkpoints |
| PBC (CellaVision DM96, Barcelona) | Unseen microscope | Development, and the board runs above |
| Matek (AML-Cytomorphology_LMU) | Unseen microscope | One final test, 14,822 cells |

The datasets are not included. Get them from their original sources and check their terms of use.

## Dashboard

The firmware draws six screens. Switch between them by touch or with the USER1 button.

<table>
  <tr>
    <td width="50%"><img src="docs/images/screen_performance.jpg" alt="Performance screen"><br><b>Performance:</b> accuracy and macro-F1</td>
    <td width="50%"><img src="docs/images/screen_speed.jpg" alt="Speed screen"><br><b>Speed:</b> benchmark and live timing</td>
  </tr>
  <tr>
    <td><img src="docs/images/screen_confusion.jpg" alt="Confusion screen"><br><b>Confusion:</b> both matrices</td>
    <td><img src="docs/images/screen_classes.jpg" alt="Classes screen"><br><b>Classes:</b> true and predicted counts</td>
  </tr>
  <tr>
    <td><img src="docs/images/screen_hardware.jpg" alt="Hardware screen"><br><b>Hardware:</b> timing, memory and system status</td>
    <td><img src="docs/images/board_lcd_v16.jpg" alt="The STM32N6570-DK board running the single-screen LCD demo"><br><b>Single-screen demo:</b> the simpler <code>wbc_lcd_v16</code> firmware</td>
  </tr>
</table>

<sub>Photos of the real board. The dashboard photos were straightened and brightened. Screens tagged "Benchmark" show the earlier laptop-assisted benchmark, so their numbers differ slightly from the v20 run above.</sub>

## Try the model

You don't need the board to classify a cell image. This runs the same int8 model on your computer, with one pass and no adaptation.

```bash
git clone https://github.com/ShivakumarSindolli/TTA-WBC.git
cd TTA-WBC
pip install numpy pillow onnxruntime
```

Save this as `try_model.py` in the repository folder:

```python
import sys, json
import numpy as np, onnxruntime as ort
from PIL import Image
sys.path.insert(0, "src")
from wbc.hostprep import prep_u8

ort.set_default_logger_severity(3)   # hide ONNX Runtime warnings

meta = json.load(open("models_wbc/smi_s0/meta.json"))
net  = ort.InferenceSession("models_wbc/smi_s0/wbc_qdq.onnx")

cell = np.asarray(Image.open(sys.argv[1]).convert("RGB").resize((128, 128)))
x = prep_u8(cell[None], meta["dg"])                                 # per-image colour normalisation
x = ((x.astype(np.float32) - 128) / 127.5).transpose(0, 3, 1, 2)    # NHWC uint8 -> NCHW float

out = net.run(None, {"image": x})
logits = next(o.ravel() for o in out if o.size == 5)                # the other output is the 1280-d feature
p = np.exp(logits - logits.max()); p /= p.sum()
for c, v in sorted(zip(meta["classes"], p), key=lambda t: -t[1]):
    print(f"{c:11s} {v:6.1%}")
```

```bash
python try_model.py my_cell.png
```

Use an image with one stained white blood cell in the centre, cropped like the one on the live screen.

## Run it on the board

> [!IMPORTANT]
> A fresh clone can't build the firmware or run every script yet. These parts are missing:
> - **Shared Python code:** the `cam17` package, `train.py` and `board_stream.py`. The training, export, compile and board-streaming scripts import them.
> - **ST files:** ST Edge AI Core 4.1, its `NPU_Validation` project (expected in `fw/`), STM32CubeN6 and the board tools. Install these from ST.
> - **Data:** the cell images in `wbc_data_demo/`.

<details>
<summary><b>Commands, once those parts are in place</b></summary>
<br>

Run these on Ubuntu, from the repository folder, with the board in development mode and both USB cables connected.

```bash
export PYTHONPATH=/opt/ST/STEdgeAI/4.1/Utilities/scripts/ai_runner
MODEL=models_wbc/smi_s0
BUILD=build_wbc/wbc_smi_s0
BENCH=runs_wbc_board/compare_2000.json

# 1. Compile the model for the NPU
bash scripts/wbc/compile_wbc.sh $MODEL

# 2. Create the LCD project, then the dashboard project (once)
bash scripts/wbc/lcd/setup_lcd_project.sh $BUILD $MODEL
WBC_LCD_SRC=firmware/wbc_lcd_v16 bash scripts/wbc/lcd/update_lcd_project.sh
bash scripts/wbc/dash/setup_dash_project.sh $BUILD $MODEL $BENCH
WBC_DASH_SRC=firmware/wbc_dash_v20 bash scripts/wbc/dash/update_dash_project.sh
bash scripts/wbc/dash/regen_dash_params.sh $BUILD $MODEL $BENCH

# 3. Load the dashboard and send 20 cells
bash scripts/wbc/dash/board_load_dash.sh $BUILD
python scripts/wbc/dash/dash_stream_wbc.py --model-dir $MODEL --data-root wbc_data_demo --n 20 --delay 2
```

The firmware runs from RAM, so load it again after a power cycle. LAME remembers recent cells, so also reload before any run you want to repeat exactly.

</details>

## Repository layout

```text
TTA-WBC/
├── src/wbc/            Preprocessing, training recipes, TTA methods, metrics
├── scripts/wbc/        Data preparation, training, evaluation, export, quantisation
│   ├── lcd/            Build and load the single-screen demo
│   └── dash/           Build, load and check the dashboard
├── firmware/
│   ├── wbc_dash_v20/   Current dashboard firmware
│   ├── wbc_dash/       First dashboard version, used by the setup script
│   ├── wbc_lcd_v16/    Current single-screen demo
│   └── wbc_lcd/        First demo version, used by the setup script
├── models_wbc/smi_s0/  Float and int8 ONNX models with their settings
├── runs_wbc_board/     Recorded board results
├── tests/              Smoke tests and firmware checks
└── docs/               Design notes for each step
```

Good places to start reading: [dataset splits](docs/WBC.md), [robust training](docs/WBC_DG.md), [adaptation methods](docs/WBC_TTA2.md), [deployment](docs/WBC_DEPLOY.md) and [dashboard design](docs/WBC_DASH_v17.md).

## Limitations

- **Basophils are mostly missed.** In the earlier benchmark, Source found 15.2 % of them and TTA8 + LAME found 11.4 %. Most were read as lymphocytes or monocytes.
- **Adaptation doesn't always help.** On Matek, macro-F1 for the seed deployed here fell from 0.709 to 0.692 with TTA8 + LAME.
- **PBC was used for development.** The board results come from PBC cells, so they are not an untouched test. Matek was the held-out test, and it was run on the training machine, not on the board.
- **Research only.** This is not a medical device and must not be used for diagnosis.

## Acknowledgements

- **LAME** comes from Boudiaf et al., CVPR 2022.
- **Cell images** come from the Raabin-WBC, PBC and AML-Cytomorphology_LMU datasets.
- **The dashboard font** is Inter, under the SIL Open Font License 1.1.
