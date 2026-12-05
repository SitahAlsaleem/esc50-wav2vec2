"""Numbers for the model card: per-category accuracy, disparate-impact ratio, compute footprint.

Run from the repo root after evaluate.py (results/perclass_*.csv) and run_experiments.py (results/exp/*.json):
    python model_card_stats.py --watts 70 --kg_per_kwh 0.45
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

CATEGORIES = {
    "Animals": ["dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow"],
    "Natural soundscapes & water": ["rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
                                    "water_drops", "wind", "pouring_water", "toilet_flush", "thunderstorm"],
    "Human, non-speech": ["crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps",
                          "laughing", "brushing_teeth", "snoring", "drinking_sipping"],
    "Interior / domestic": ["door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks",
                            "can_opening", "washing_machine", "vacuum_cleaner", "clock_alarm",
                            "clock_tick", "glass_breaking"],
    "Exterior / urban": ["helicopter", "chainsaw", "siren", "car_horn", "engine", "train",
                         "church_bells", "airplane", "fireworks", "hand_saw"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watts", type=float, default=70.0, help="T4 board power (TDP)")
    ap.add_argument("--kg_per_kwh", type=float, default=0.45, help="assumed grid carbon intensity")
    a = ap.parse_args()

    rows = []
    for f in sorted(glob.glob("results/perclass_*.csv")):
        df = pd.read_csv(f).set_index("class")
        df.index = [str(i).strip().lower().replace(" ", "_") for i in df.index]
        r = {"file": Path(f).stem.replace("perclass_", "")}
        for cat, names in CATEGORIES.items():
            r[cat] = 100 * df.loc[[n for n in names if n in df.index], "accuracy"].mean()
        vals = [r[c] for c in CATEGORIES]
        r["DI ratio (min/max)"] = min(vals) / max(vals) if max(vals) else float("nan")
        r["worst classes"] = ", ".join(f"{k} {100*v:.0f}%" for k, v in df["accuracy"].nsmallest(5).items())
        rows.append(r)
    if rows:
        out = pd.DataFrame(rows)
        print(out.drop(columns="worst classes").round(2).to_markdown(index=False)
              if hasattr(out, "to_markdown") else out.round(2).to_string(index=False))
        print()
        for r in rows:
            print(r["file"], "-> lowest-accuracy classes:", r["worst classes"])
    else:
        print("No results/perclass_*.csv found. Run evaluate.py first.")

    mins = 0.0
    n = 0
    for f in glob.glob("results/exp/*.json"):
        d = json.loads(Path(f).read_text())
        mins += d.get("train_minutes", 0) or 0
        n += 1
    hours = mins / 60
    kwh = hours * a.watts / 1000
    print(f"\nRuns found: {n}; logged training time: {hours:.2f} GPU-h (feature caching not included)")
    print(f"Energy at {a.watts:.0f} W: {kwh:.3f} kWh; CO2e at {a.kg_per_kwh} kg/kWh: {kwh*a.kg_per_kwh:.3f} kg")


if __name__ == "__main__":
    main()
