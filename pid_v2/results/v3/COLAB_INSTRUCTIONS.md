# Colab Instructions — Item 3 DeBERTa Baseline

## Why run in Colab
PyTorch cannot be installed locally (124 MB wheel, ~25 kB/s connection).
Google Colab provides a free T4 GPU and fast download.

## Steps

### 1. Prepare the zip
On your local machine:
```
# Zip only what Colab needs
cd prompt_injection_defense/pid_v2
zip -r pid_v2_colab.zip data/*.jsonl detector.py eval_lobo2.py metrics_v3.py paths.py wp2_deberta_colab.py evaluation/data/combined_large/benign.json
```
Or on Windows PowerShell:
```powershell
Compress-Archive -Path data\*.jsonl,detector.py,eval_lobo2.py,metrics_v3.py,paths.py,wp2_deberta_colab.py -DestinationPath pid_v2_colab.zip
```

### 2. Upload to Colab
Open https://colab.research.google.com
Runtime -> Change runtime type -> T4 GPU

```python
from google.colab import files
files.upload()   # upload pid_v2_colab.zip
```

### 3. Install and run
```python
!unzip pid_v2_colab.zip -d pid_v2
!pip install transformers accelerate scikit-learn scipy -q

!python pid_v2/wp2_deberta_colab.py \
    --pid_v2_dir pid_v2 \
    --out_dir    /content/results_deberta \
    --model      microsoft/deberta-v3-small \
    --max_len    48 \
    --lr         2e-5 \
    --epochs     3 \
    --seeds 0 1 2
```

Expected time: ~45 min on T4 GPU for all seeds + folds.

### 4. Download results
```python
from google.colab import files
import shutil
shutil.make_archive('/content/results_deberta', 'zip', '/content/results_deberta')
files.download('/content/results_deberta.zip')
```

### 5. Integrate locally
Unzip and copy `item3_baselines.json` to `pid_v2/results/v3/`.
The score .npz files go to `pid_v2/results/v3/scores/`.
Then update SUMMARY_V3.md with the new numbers.

## Model card
- Primary: `microsoft/deberta-v3-small`
  - License: MIT
  - ~44M parameters
  - https://huggingface.co/microsoft/deberta-v3-small
- Fallback: `distilroberta-base`
  - License: Apache 2.0
  - ~82M parameters
  - https://huggingface.co/distilroberta-base

## Contamination note
Both models are pre-trained on large web corpora that may include
prompt-injection-related text. The fine-tuning is on our own data splits.
The ProtectAI zero-shot model (if tested) should be labelled
"zero-shot, possible contamination with public benchmarks".
