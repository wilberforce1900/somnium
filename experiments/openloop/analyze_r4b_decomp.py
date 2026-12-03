#!/usr/bin/env python3
"""P0 Zero-GPU analysis: decompose R4b open-loop error compounding (Somnium vs AR).

Reads existing `openloop_k4_s0.final.json` and `openloop_k4_s1.final.json`
without requiring GPU or PyTorch, and prints per-step MSE/R2 increments,
early-transition (k=1->3) vs late-drift (k=4->16) shares, and k=1 vs rollout
gap attribution.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED_FILES = [
    HERE / "openloop_k4_s0.final.json",
    HERE / "openloop_k4_s1.final.json",
]


def load_runs() -> list[dict]:
    runs = []
    for path in SEED_FILES:
        with path.open("r", encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def analyze_run(run: dict) -> dict:
    ks = [str(k) for k in range(1, run["max_k"] + 1)]
    mse_som = [float(run["mse_som"][k]) for k in ks]
    mse_ar = [float(run["mse_ar"][k]) for k in ks]
    mse_copy = [float(run["mse_copy"][k]) for k in ks]
    r2_som = [float(run["r2_som"][k]) for k in ks]
    r2_ar = [float(run["r2_ar"][k]) for k in ks]

    steps = []
    for idx, k in enumerate(range(1, run["max_k"] + 1)):
        if idx == 0:
            dmse_som = mse_som[0]
            dmse_ar = mse_ar[0]
            ratio_som = 1.0
            ratio_ar = 1.0
        else:
            dmse_som = mse_som[idx] - mse_som[idx - 1]
            dmse_ar = mse_ar[idx] - mse_ar[idx - 1]
            ratio_som = mse_som[idx] / max(mse_som[idx - 1], 1e-12)
            ratio_ar = mse_ar[idx] / max(mse_ar[idx - 1], 1e-12)
        steps.append(
            {
                "k": k,
                "mse_som": mse_som[idx],
                "mse_ar": mse_ar[idx],
                "mse_copy": mse_copy[idx],
                "r2_som": r2_som[idx],
                "r2_ar": r2_ar[idx],
                "delta_r2": r2_som[idx] - r2_ar[idx],
                "dmse_som": dmse_som,
                "dmse_ar": dmse_ar,
                "ratio_som": ratio_som,
                "ratio_ar": ratio_ar,
            }
        )

    som_rise_total = mse_som[-1] - mse_som[0]
    som_rise_1_3 = mse_som[2] - mse_som[0]
    som_rise_4_16 = mse_som[-1] - mse_som[2]

    ar_rise_total = mse_ar[-1] - mse_ar[0]
    ar_rise_1_3 = mse_ar[2] - mse_ar[0]
    ar_rise_4_16 = mse_ar[-1] - mse_ar[2]

    gap_k1 = r2_som[0] - r2_ar[0]
    gap_k16 = r2_som[-1] - r2_ar[-1]
    gap_rollout = gap_k16 - gap_k1

    return {
        "seed": run["seed"],
        "ovar": run["ovar"],
        "params_som": run["params_som"],
        "params_ar": run["params_ar"],
        "steps": steps,
        "som_k1_share_of_mse16": mse_som[0] / mse_som[-1],
        "som_k1_3_share_of_mse16": mse_som[2] / mse_som[-1],
        "som_rise_1_3_share": som_rise_1_3 / som_rise_total,
        "som_rise_4_16_share": som_rise_4_16 / som_rise_total,
        "ar_k1_share_of_mse16": mse_ar[0] / mse_ar[-1],
        "ar_k1_3_share_of_mse16": mse_ar[2] / mse_ar[-1],
        "ar_rise_1_3_share": ar_rise_1_3 / ar_rise_total,
        "ar_rise_4_16_share": ar_rise_4_16 / ar_rise_total,
        "gap_k1_pp": gap_k1,
        "gap_k16_pp": gap_k16,
        "gap_rollout_pp": gap_rollout,
        "gap_k1_frac": gap_k1 / gap_k16,
        "gap_rollout_frac": gap_rollout / gap_k16,
        "mse_gap_k1": mse_som[0] - mse_ar[0],
        "mse_gap_k3": mse_som[2] - mse_ar[2],
        "mse_gap_k8": mse_som[7] - mse_ar[7],
        "mse_gap_k16": mse_som[-1] - mse_ar[-1],
    }


def summarize_mean(analyses: list[dict]) -> dict:
    n = len(analyses)
    max_k = len(analyses[0]["steps"])
    mean_steps = []
    for idx in range(max_k):
        row = {"k": idx + 1}
        for key in (
            "mse_som",
            "mse_ar",
            "mse_copy",
            "r2_som",
            "r2_ar",
            "delta_r2",
            "dmse_som",
            "dmse_ar",
            "ratio_som",
            "ratio_ar",
        ):
            row[key] = sum(a["steps"][idx][key] for a in analyses) / n
        mean_steps.append(row)

    summary = {"steps": mean_steps}
    for key in (
        "som_k1_share_of_mse16",
        "som_k1_3_share_of_mse16",
        "som_rise_1_3_share",
        "som_rise_4_16_share",
        "ar_k1_share_of_mse16",
        "ar_k1_3_share_of_mse16",
        "ar_rise_1_3_share",
        "ar_rise_4_16_share",
        "gap_k1_pp",
        "gap_k16_pp",
        "gap_rollout_pp",
        "gap_k1_frac",
        "gap_rollout_frac",
        "mse_gap_k1",
        "mse_gap_k3",
        "mse_gap_k8",
        "mse_gap_k16",
    ):
        summary[key] = sum(a[key] for a in analyses) / n
    return summary


def print_report(analyses: list[dict], mean: dict) -> None:
    for a in analyses:
        print(f"=== Seed {a['seed']} (ovar={a['ovar']:.6f}) ===")
        print(
            "k  | MSE_som  dMSE_som ratio_s | MSE_ar   dMSE_ar  ratio_a | R2_som  R2_ar   dR2"
        )
        for s in a["steps"]:
            print(
                f"{s['k']:2d} | {s['mse_som']:.6f} {s['dmse_som']:+.6f} {s['ratio_som']:.3f}x  | "
                f"{s['mse_ar']:.6f} {s['dmse_ar']:+.6f} {s['ratio_ar']:.3f}x  | "
                f"{s['r2_som']:6.2f}  {s['r2_ar']:6.2f}  {s['delta_r2']:+6.2f}"
            )
        print(
            f"Summary s{a['seed']}: "
            f"Som rise k1->3={a['som_rise_1_3_share']*100:.1f}%, "
            f"k4->16={a['som_rise_4_16_share']*100:.1f}% | "
            f"AR rise k1->3={a['ar_rise_1_3_share']*100:.1f}%, "
            f"k4->16={a['ar_rise_4_16_share']*100:.1f}%"
        )
        print(
            f"Gap s{a['seed']}: "
            f"k1={a['gap_k1_pp']:+.2f}pp ({a['gap_k1_frac']*100:.1f}%), "
            f"rollout(k2..16)={a['gap_rollout_pp']:+.2f}pp ({a['gap_rollout_frac']*100:.1f}%), "
            f"total k16={a['gap_k16_pp']:+.2f}pp"
        )
        print()

    print("=== Mean Across Seeds (s0, s1) ===")
    print(
        f"Somnium MSE_1/MSE_16={mean['som_k1_share_of_mse16']*100:.1f}%, "
        f"MSE_3/MSE_16={mean['som_k1_3_share_of_mse16']*100:.1f}%, "
        f"rise(k1->3)={mean['som_rise_1_3_share']*100:.1f}%, "
        f"rise(k4->16)={mean['som_rise_4_16_share']*100:.1f}%"
    )
    print(
        f"AR      MSE_1/MSE_16={mean['ar_k1_share_of_mse16']*100:.1f}%, "
        f"MSE_3/MSE_16={mean['ar_k1_3_share_of_mse16']*100:.1f}%, "
        f"rise(k1->3)={mean['ar_rise_1_3_share']*100:.1f}%, "
        f"rise(k4->16)={mean['ar_rise_4_16_share']*100:.1f}%"
    )
    print(
        f"R2 Gap  k1={mean['gap_k1_pp']:+.2f}pp ({mean['gap_k1_frac']*100:.1f}%), "
        f"rollout(k2..16)={mean['gap_rollout_pp']:+.2f}pp ({mean['gap_rollout_frac']*100:.1f}%), "
        f"k16={mean['gap_k16_pp']:+.2f}pp"
    )
    print(
        f"MSE Gap k1={mean['mse_gap_k1']:+.6f}, "
        f"k3={mean['mse_gap_k3']:+.6f}, "
        f"k8={mean['mse_gap_k8']:+.6f}, "
        f"k16={mean['mse_gap_k16']:+.6f}"
    )


def main() -> None:
    runs = load_runs()
    analyses = [analyze_run(r) for r in runs]
    mean = summarize_mean(analyses)
    print_report(analyses, mean)


if __name__ == "__main__":
    main()
