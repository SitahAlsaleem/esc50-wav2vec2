"""One-slide demo figure: the same test clips, answered by the Mel-CNN and by Wav2Vec + linear head.

Run from the repo root in Colab (checkpoints/ and cache/ must exist):
    python demo_figure.py --root ESC-50
Writes:
    results/demo_card.png        16:9 figure for the slide (3 clips: both right / only CNN right / both wrong)
    results/demo_clips/*.wav     the same 3 audio clips, to play live from your laptop
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.cached import CachedFeatures
from data.esc50 import TEST_FOLDS, ESC50Dataset
from train import build_model

TEAL, ORANGE, GRAY, INK = "#1EA799", "#B85A12", "#B8B5A8", "#0E2932"
BAR_ORANGE = "#E78239"
BG = "#F5F3ED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ESC-50")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--only", choices=["all", "interior"], default="interior",
                    help="interior = the 10 interior/domestic classes (smart-home use case)")
    ap.add_argument("--pick_seed", type=int, default=42, help="change to get different example clips")
    a = ap.parse_args()

    ds = ESC50Dataset(a.root, TEST_FOLDS, feature="mel", augment=False)
    cf = CachedFeatures(Path(a.cache_dir) / f"w2v_L{a.layer}_test.pt")
    pos = {Path(f).name: i for i, f in enumerate(cf.filenames)}
    order = [pos[f] for f in ds.filenames]          # cached row for each test clip
    y = ds.labels.numpy()
    assert (cf.labels[order].numpy() == y).all(), "cache and dataset labels differ"

    meta = pd.read_csv(Path(a.root) / "meta" / "esc50.csv")
    names = meta.drop_duplicates("target").sort_values("target")["category"].tolist()

    cnn = build_model("mel_cnn")
    cnn.load_state_dict(torch.load(f"checkpoints/mel_cnn_seed{a.seed}.pt", map_location="cpu"))
    lin = build_model("w2v_linear")
    lin.load_state_dict(torch.load(f"checkpoints/w2v_linear_L{a.layer}_seed{a.seed}.pt", map_location="cpu"))
    cnn.eval(); lin.eval()
    with torch.no_grad():
        xm = torch.stack([ds[i][0] for i in range(len(ds))])
        p_c = torch.softmax(cnn(xm), 1).numpy()
        xw = torch.stack([cf.feats[j].float() for j in order])
        p_w = torch.softmax(lin(xw), 1).numpy()

    interior = ["door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks", "can_opening",
                "washing_machine", "vacuum_cleaner", "clock_alarm", "clock_tick", "glass_breaking"]
    keep = np.isin(y, [names.index(n) for n in interior]) if a.only == "interior" else np.ones(len(y), bool)
    ok_c, ok_w = p_c.argmax(1) == y, p_w.argmax(1) == y
    groups = [("Both right", keep & ok_c & ok_w), ("Only the CNN right", keep & ok_c & ~ok_w),
              ("Both wrong", keep & ~ok_c & ~ok_w)]
    rng = np.random.default_rng(a.pick_seed)
    picks = []
    for title, mask in groups:
        idx = np.flatnonzero(mask)
        if len(idx):
            picks.append((title, int(rng.choice(idx))))

    fig, axes = plt.subplots(len(picks), 3, figsize=(16, 9), dpi=120,
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig.patch.set_facecolor(BG)
    axes = np.atleast_2d(axes)
    out = Path("results/demo_clips"); out.mkdir(parents=True, exist_ok=True)
    for r, (title, i) in enumerate(picks):
        mel = ds.to_db(ds.mel(ds.waves[i])).squeeze().numpy()
        ax = axes[r, 0]
        ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"{title}: true = {names[y[i]]}", loc="left", fontsize=15, color=INK, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for c, (probs, model, col) in enumerate([(p_c[i], "Mel-CNN", TEAL), (p_w[i], "Wav2Vec + linear", ORANGE)], 1):
            ax = axes[r, c]
            top = np.argsort(-probs)[:3][::-1]
            ax.barh([names[k] for k in top], probs[top],
                    color=[(BAR_ORANGE if model.startswith("Wav2Vec") else TEAL) if k == y[i] else GRAY for k in top])
            ax.set_xlim(0, 1); ax.set_facecolor(BG)
            ax.tick_params(labelsize=13)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{model}  {'correct' if top[-1] == y[i] else 'wrong'}", loc="left",
                         fontsize=14, color=col, fontweight="bold")
        shutil.copy(Path(a.root) / "audio" / ds.filenames[i], out / f"{r+1}_{names[y[i]]}_{ds.filenames[i]}")
        print(r + 1, title, names[y[i]], ds.filenames[i],
              f"CNN={names[p_c[i].argmax()]} ({p_c[i].max():.2f})  W2V={names[p_w[i].argmax()]} ({p_w[i].max():.2f})")
    fig.tight_layout()
    fig.savefig("results/demo_card.png", facecolor=fig.get_facecolor())
    print("saved results/demo_card.png and results/demo_clips/")


if __name__ == "__main__":
    main()
