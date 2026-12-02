# Soccer Penalty Direction Prediction

This project tries to predict where a soccer player will kick a penalty by looking at video **before the foot touches the ball**. It compares a model that watches a short sequence of frames with one that looks at just the final frame. It also compares both models with simpler methods based on pose data and the most common direction.

The current dataset supports an **exploratory left-versus-right comparison**. It has only one center kick, so the project cannot reliably train or evaluate a left/center/right model yet. Directions are labeled from the goalkeeper's point of view.

The [final results summary](docs/final_results/FINAL_RESULTS.md) can be read without downloading the dataset or running training.

## What you need

- Python 3.10 or newer
- The project files on your computer
- For processing data or training: the [Mendeley version 2 dataset](https://data.mendeley.com/datasets/brx9bsxnpx/2)
- Enough free disk space for the downloaded videos and generated clips

Open a terminal **inside this project folder**. On Windows, use PowerShell. On macOS or Linux, use Terminal.

## 1. Set up Python

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the activation command again whenever you open a new terminal. If PowerShell blocks the activation script, open Command Prompt in the project folder and run `.venv\Scripts\activate.bat` instead.

## 2. Prepare the dataset

Download the dataset ZIP linked above and place it in this project folder with the name `dataset.zip`. Then run these commands in the activated environment. They are the same on Windows, macOS, and Linux:

```text
python -m src.data.unpack --archive dataset.zip
python -m src.data.manifest --csv data/raw/penalty_pose_keypoints.csv --videos data/raw/videos --output data/processed/manifest.jsonl
python -m src.data.audit --manifest data/processed/manifest.jsonl --output data/processed/contact_audit.jpg
python -m src.data.preprocess --manifest data/processed/manifest.jsonl --output data/processed/clips
```

The first command extracts the videos and pose data. The next commands match kicks to videos, create an image for checking the ball-contact labels, and make short video clips for training. **Check `data/processed/contact_audit.jpg` against the source videos** before relying on the results. You only need to prepare the dataset once.

## 3. Run the comparison

The following command works on Windows, macOS, and Linux using the CPU:

```text
python -m src.compare_single_frame --device cpu
```

It trains the sequence model and single-frame model across five data splits and three points before contact. This can take a long time on a CPU. If it stops partway through, run the same command with `--resume` added.

For a supported GPU, replace `cpu` with `mps` on an Apple Silicon Mac or `cuda` on a machine with a working NVIDIA CUDA PyTorch installation. If the requested device is unavailable, the program will report an error. The first training run may download pretrained model weights.

Results are saved under `results/metrics/professor_comparison_v2/`. Open `comparison.csv` for a simple table or `macro_f1_comparison.png` for a chart. `summary.json` contains the full metrics.

## Other useful commands

- Run the original sequence-model experiment: `python -m src.experiments --device cpu --binary`
- Run the automated checks: `python -m pytest -q`
- See all comparison options: `python -m src.compare_single_frame --help`

The original experiment and the comparison each have their own output folder. Add `--resume` to the **same command and output folder** after an interrupted training run.

<<<<<<< HEAD
For experiment details, checkpoint use, and reporting notes, see [FINAL_PROJECT_GUIDE.md](FINAL_PROJECT_GUIDE.md).
=======
Copy a deployable checkpoint for the desired horizon from the GPU machine to the local machine, for example with `scp` or removable storage. The raw input clip must **already end at that horizon before ball contact**; the command uses its last 16 frames. The tool cannot verify this timing from an arbitrary video.

To make an uncropped clip from an indexed dataset video, run:

```bash
python -m src.data.trim --kick-id 3-9 --horizon 0.2 \
  --output data/processed/demo_3-9_0.2.mp4
```

```bash
python -m src.predict --video path/to/precontact.mov \
  --checkpoint path/to/final_0.2.pt --horizon 0.2 --device cpu
```

The CPU path uses YOLOv8n to find the kicker. Its weights may need to be downloaded once or copied locally; pass `--detector-weights path/to/yolov8n.pt` if needed. If multiple people cannot be distinguished reliably, the command errors and accepts `--kicker-box CX CY W H` in source-video pixels. A binary checkpoint returns only left/right probabilities. A future three-class checkpoint will return all three.

Run local checks with `pytest -q`. The tests cover contact-safe frame selection, edge crops, batch reruns, grouped splits, epoch resume, and CPU checkpoint inference without requiring the full data archive.

## Current limitations

- The contact-audit sheet is for human verification; the code cannot certify label semantics from video automatically.
- One center kick is insufficient for credible three-class training or cross-validation. The released data supports exploratory left/right experiments only.
- Automatic kicker selection requires an available YOLO weight file and can fail on crowded or ball-obscured footage. The explicit box option is the fallback.
- End-to-end CPU latency and GPU training metrics must be measured on their intended machines; the local development environment is not a substitute for the NVIDIA run.

---

## Professor-requested single-frame comparison (integrated November 2026)

See **[FINAL_PROJECT_GUIDE.md](FINAL_PROJECT_GUIDE.md)** for installation, verification,
reproducible paired five-fold comparison commands, resume instructions, and research caveats.
The new command is `python -m src.compare_single_frame --device mps --epochs 15 --batch-size 4`.
It compares a frozen pretrained MobileNetV3-Small + GRU with a frozen pretrained
MobileNetV3-Small single-frame linear classifier at 1.0s, 0.5s and 0.2s.
The binary left/right experiment excludes center kicks; no new scores are asserted until training runs.\n\n<!-- FINAL SUBMISSION LINKS START -->

## Final Project Submission

### Project Presentation

- [Recorded Presentation (3 minutes)](https://youtu.be/Gf7ZuhL49LA)
- [Live Model Demonstration (1 minute)](https://youtu.be/NN8qA3KNZOg)
- [Google Slides Presentation](https://docs.google.com/presentation/d/18JuV-VKLehvmJ0vfKho43v5gNoHzmJAGzuHSjDGsyYY/edit?usp=sharing)

### Final Report

- [Final Report (PDF)](docs/final_report/Soccer_Penalty_Final_Report.pdf)
- [Final Report (Word)](docs/final_report/Soccer_Penalty_Final_Report.docx)

### Presentation File

- [PowerPoint Presentation](docs/presentation/Soccer_Penalty_Final_Presentation.pptx)

### Experimental Results

- [Final Results Summary](docs/final_results/FINAL_RESULTS.md)
- [Model Comparison CSV](docs/final_results/comparison.csv)
- [Experimental Configuration](docs/final_results/run_config.json)

### Team Members

- Abdul-Azeem Opakunle
- Zackary Butz

<!-- FINAL SUBMISSION LINKS END -->
\n
>>>>>>> df95814 (Finalize semester project presentation and report)
