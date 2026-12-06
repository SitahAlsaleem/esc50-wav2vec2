"""Robustness check for the model card (S3): accuracy on the TEST fold under added noise, low volume and clipping.

Usage (Colab, from the repo root, after the seed-42 checkpoints exist in checkpoints/):
    python noise_robustness.py --root ESC-50
Output: results/robustness.csv and a printed markdown table.
Note: this is a perturbation test, not an adversarial attack. No model is retrained.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import Wav2Vec2Model

from data.esc50 import TEST_FOLDS, ESC50Dataset
from train import build_model
from utils.seed import set_seed


def add_noise(w, snr_db, g):
    p_sig = w.pow(2).mean(dim=1, keepdim=True)
    p_noise = p_sig / (10 ** (snr_db / 10))
    return w + torch.randn(w.shape, generator=g) * p_noise.sqrt()


def perturbations(waves, g):
    yield "clean", waves
    for snr in (20, 10, 0):
        yield f"noise {snr} dB SNR", add_noise(waves, snr, g)
    yield "volume x0.1", waves * 0.1
    peak = waves.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    yield "clipping (x10, clip at peak)", (waves * 10).clamp(-peak, peak)


@torch.no_grad()
def acc_mel(model, waves, labels, ds, dev):
    x = torch.stack([ds.to_db(ds.mel(w)).unsqueeze(0) for w in waves])
    pred = torch.cat([model(x[i:i + 64].to(dev)).argmax(1).cpu() for i in range(0, len(x), 64)])
    return (pred == labels).float().mean().item() * 100


@torch.no_grad()
def acc_w2v(model, enc, layer, waves, labels, dev):
    preds = []
    for i in range(0, len(waves), 16):
        x = waves[i:i + 16].to(dev)
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)
        h = enc(x, output_hidden_states=True).hidden_states[layer].half().float()
        preds.append(model(h).argmax(1).cpu())
    return (torch.cat(preds) == labels).float().mean().item() * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ESC-50")
    ap.add_argument("--layer", type=int, default=12)
    a = ap.parse_args()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ESC50Dataset(a.root, TEST_FOLDS, feature="mel", augment=False)
    waves, labels = ds.waves, ds.labels
    enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()

    models = {}
    for name, ck in [("Mel-CNN", ("mel_cnn", "mel_cnn_seed42")),
                     ("Wav2Vec L12 + linear", ("w2v_linear", f"w2v_linear_L{a.layer}_seed42")),
                     ("Wav2Vec L12 + attention", ("w2v_attn", f"w2v_attn_L{a.layer}_seed42"))]:
        m = build_model(ck[0]).to(dev)
        m.load_state_dict(torch.load(Path("checkpoints") / f"{ck[1]}.pt", map_location=dev))
        models[name] = (ck[0], m.eval())

    g = torch.Generator().manual_seed(42)
    rows = []
    for pname, pw in perturbations(waves, g):
        r = {"condition": pname}
        for name, (kind, m) in models.items():
            r[name] = acc_mel(m, pw, labels, ds, dev) if kind == "mel_cnn" else acc_w2v(m, enc, a.layer, pw, labels, dev)
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/robustness.csv", index=False)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
