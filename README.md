# Environmental Sound Classification on ESC-50: Mel-CNN vs. frozen Wav2Vec 2.0 (Track 3)

King Faisal University, Machine Learning course project (Dr. Mohan Gounder). Authors: Sitah Alsaleem, Maysa Aljohani.

We compare three models on ESC-50 using the official folds (train 1-3 = 1,200 clips, validation 4 = 400, test 5 = 400):

| # | Model | Idea |
|---|-------|------|
| 1 | 2D-CNN on log-Mel spectrograms (1.19M params) | strong baseline trained from scratch |
| 2 | Frozen `facebook/wav2vec2-base` (layer 12) + linear head (40K params) | value of speech pre-training |
| 3 | Frozen `facebook/wav2vec2-base` (layer 12) + temporal attention head (237K params) | value of learned temporal attention |

Ablation controls: a uniform-weight pooling head (same size as the linear head, weight 1/T over time) and the CNN without augmentation.

## Main results (test fold, 5 seeds: 42, 7, 123, 2024, 31; mean ± std)

| Model | Test accuracy (%) | Macro F1 (%) | Val accuracy (%) |
|-------|-------------------|--------------|------------------|
| Mel-CNN | **75.7 ± 1.6** | 74.1 ± 1.8 | 81.9 ± 1.3 |
| Mel-CNN, no augmentation | 75.2 ± 2.3 | - | - |
| Wav2Vec L12 + linear | 43.3 ± 0.9 | - | - |
| Wav2Vec L12 + uniform (control) | 43.5 ± 0.8 | - | - |
| Wav2Vec L12 + attention | 38.6 ± 0.6 | - | 48.3 ± 1.8 |

Findings: the from-scratch Mel-CNN clearly beats the frozen speech-pretrained encoder; learned attention does not help (and appears to hurt) compared with simple averaging; augmentation is not what drives the CNN result. The Wav2Vec heads overfit (train-validation gap 36-41 points).
Hyperparameter search (seed 42, lr {1e-3, 3e-4, 1e-4} x dropout {0.3, 0.5}, chosen on validation accuracy) did not change the ranking. Full tables: `results/tables.md`, `results/summary_all.csv`, `results/tuning_log.csv`.

Seed-42 single-run metrics (precision / recall / macro-F1 / ROC-AUC): CNN 77.6 / 75.3 / 74.1 / 0.990; linear 45.5 / 43.5 / 42.2 / 0.914; attention 40.2 / 38.3 / 37.4 / 0.902.

### Per sound category (test accuracy %, seed 42, 80 clips per category)

| Model | Animals | Natural | Human non-speech | Interior | Exterior / urban | Min/max |
|-------|---------|---------|------------------|----------|------------------|---------|
| Mel-CNN | 77.5 | 78.8 | 78.8 | 76.3 | 65.0 | 0.83 |
| Wav2Vec + linear | 48.8 | 45.0 | 47.5 | 41.3 | 35.0 | 0.72 |
| Wav2Vec + attention | 41.3 | 45.0 | 32.5 | 38.8 | 33.8 | 0.72 |

### Robustness to perturbations (test accuracy %, seed 42, no retraining)

| Condition | Mel-CNN | Wav2Vec + linear | Wav2Vec + attention |
|-----------|---------|------------------|---------------------|
| clean | 75.2 | 43.5 | 38.2 |
| noise 20 dB SNR | 66.3 | 27.8 | 25.2 |
| noise 10 dB SNR | 41.5 | 15.3 | 14.7 |
| noise 0 dB SNR | 8.7 | 4.5 | 5.0 |
| volume x0.1 | 53.5 | 43.5 | 38.2 |
| clipping (x10, clip at peak) | 49.3 | 33.0 | 27.3 |

This is a perturbation test, not an adversarial attack.

## Reproduce (Google Colab, GPU: Runtime > Change runtime type > T4)

```bash
git clone https://github.com/SitahAlsaleem/esc50-wav2vec2.git
cd esc50-wav2vec2
bash capture_env.sh          # writes results/environment.txt and requirements.lock.txt
bash run.sh                  # seed-42 pipeline: check data, train 3 models, evaluate
```

Full paper experiments (resumable; skips runs whose `results/exp/<name>.json` exists, so it can be restarted after a disconnect):

```bash
python run_experiments.py --stages main ablation tune --mirror /content/drive/MyDrive/esc50_results
python aggregate_results.py            # results/summary_all.csv, tuning_log.csv, tables.md
python plot_history.py                 # results/convergence.png (seed 42)
```

Step by step:

```bash
python check_data.py --root ESC-50                       # fold sizes + leakage check
python train.py --model mel_cnn --root ESC-50 --seed 42  # also: --no_augment
python cache_features.py --root ESC-50 --layer 12        # frozen encoder features, cached once
python train.py --model w2v_linear --layer 12            # also w2v_attn, w2v_uniform; --lr, --dropout
python evaluate.py --model mel_cnn --root ESC-50         # also w2v_linear / w2v_attn --layer 12
python model_card_stats.py --watts 70 --kg_per_kwh 0.45  # per-category accuracy + compute footprint
python noise_robustness.py --root ESC-50                 # perturbation test (needs checkpoints)
```

Completed runs: 37 of the 47 defined (15 main, 10 ablation, 12 tuning). The 10 layer-8 runs in the ablation stage were not completed (they need `python cache_features.py --root ESC-50 --layer 8` first); an earlier single-seed layer-8 attention run reached 33.25% test accuracy.

## Experimental setup

- Audio: 16 kHz mono, 5 s (80,000 samples). Mel-CNN input: 64 mel bins, n_fft 1024, hop 320, top_db 80 -> (1, 64, 251).
- CNN augmentation (train only, on the waveform): circular shift +-0.5 s and Gaussian noise (std 0.01 x U(0,1) x clip std).
- Wav2Vec: frozen `facebook/wav2vec2-base` (94.4M params, pre-trained on LibriSpeech, not fine-tuned), per-clip normalisation, hidden states cached as fp16 (N, 249, 768).
- Training: AdamW (lr 1e-3, weight decay 1e-2), label smoothing 0.1, cosine schedule, up to 80 epochs, batch 32, early stopping (patience 15) on validation accuracy, best-validation checkpoint, test set evaluated once. Seeds cover Python, NumPy and PyTorch (deterministic cuDNN).
- Environment (Colab): Python 3.13, PyTorch 2.14 (CUDA 13.0), torchaudio 2.11, transformers 5.22, scikit-learn 1.6, NumPy 2.4, Tesla T4. Exact versions: `results/environment.txt`, `requirements.lock.txt`.
- Compute: 1.30 GPU-hours of logged training for 37 runs (T4), about 0.09 kWh and 0.04 kg CO2e at an assumed 70 W and 0.45 kg/kWh (feature caching not included).

## Repository structure

```
data/            ESC-50 dataset with official folds, cached-feature dataset
models/          mel_cnn.py, wav2vec_heads.py (linear, uniform, attention heads)
utils/           seeding
train.py         training (one run); evaluate.py  test-fold metrics, confusion matrix, per-class CSV
cache_features.py   frozen Wav2Vec feature cache; layer_sweep.py  layer-wise linear probe
run_experiments.py  resumable runner (main / ablation / tune); aggregate_results.py  mean ± std tables
plot_history.py  convergence figure; model_card_stats.py  category and compute stats
noise_robustness.py  noise / volume / clipping test; capture_env.sh  environment capture
esc50_demo.ipynb Component 1 demo notebook
results/         json logs, tables, figures (created by the scripts)
```

## Limitations

Frozen encoder only (no fine-tuning); layer 12 only in the 5-seed matrix; one fixed split with 400 test clips (8 per class), so standard deviations reflect training randomness, not split variation, and no significance tests were run; only one speech-pretrained encoder; CNN used default hyperparameters; ESC-50 results do not show real-world robustness. See the paper and model card for details.

## Data, licence and citation

ESC-50 is not included; it is downloaded from https://github.com/karolpiczak/ESC-50 and is available under the Creative Commons Attribution Non-Commercial licence (see that repository for per-clip details). Use for non-commercial research and teaching only.

- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," Proc. 23rd ACM Int. Conf. Multimedia, Brisbane, 2015.
- A. Baevski, H. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," NeurIPS 2020.
