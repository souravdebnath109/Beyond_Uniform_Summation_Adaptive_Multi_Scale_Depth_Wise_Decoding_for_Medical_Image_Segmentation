
import re
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lib.network_v2 import EMCADNet


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "ISIC2018"

CHECKPOINTS = {
    "Pretrained": "./pretrained_pth/1_EMCAD_v2_ISIC2018_best.pth",
    "Scratch": "./checkpoints/1_emcad_from_scratch_ISIC2018/1_emcad_from_scratch_ISIC2018_best.pth",
}

OUTPUT_DIR = Path("./gate_ablation_ISIC2018")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SIZES = [1, 3, 5]

# Optional: specify exact gate parameter names in stage order
# MSCB1, MSCB2, MSCB3, MSCB4.
# Leave as None for automatic detection.
GATE_NAMES = None


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(checkpoint):

    model = EMCADNet(
        num_classes=1,
        kernel_sizes=KERNEL_SIZES.copy(),
        expansion_factor=2,
        dw_parallel=True,
        add=True,
        lgag_ks=3,
        activation="relu6",
        encoder="pvt_v2_b0",
        pretrain=False,
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    # Handle wrapped checkpoints
    for key in ["state_dict", "model_state_dict", "model"]:
        if isinstance(state.get(key), dict):
            state = state[key]
            break

    # Remove DataParallel prefix
    state = {
        k[7:] if k.startswith("module.") else k: v
        for k, v in state.items()
    }

    # Remove profiling buffers
    state = {
        k: v for k, v in state.items()
        if not (
            k.split(".")[-1] in {"total_ops", "total_params"}
            and k not in model.state_dict()
        )
    }

    # Strict loading prevents missing gate parameters
    model.load_state_dict(state, strict=True)

    model.eval()

    return model


# ============================================================
# GATE PARAMETER DETECTION
# ============================================================

def detect_gate_parameters(model):

    parameters = dict(model.named_parameters())

    if GATE_NAMES is not None:

        if len(GATE_NAMES) != 4 or len(set(GATE_NAMES)) != 4:
            raise ValueError("Specify four unique gate names.")

        return {
            stage: (name, parameters[name])
            for stage, name in enumerate(GATE_NAMES, start=1)
        }

    # The proposed architecture contains four gate vectors,
    # each consisting of three learnable scalar logits.
    candidates = {
        name: param
        for name, param in parameters.items()
        if param.numel() == 3
    }

    print("\nCandidate gate parameters:")

    for name, param in candidates.items():
        print(f"{name}: {tuple(param.shape)}")

    gates = {}

    for name, param in candidates.items():

        match = re.search(
            r"mscam_?([1-4])(?:\.|$)",
            name,
            flags=re.IGNORECASE
        )

        if match is None:
            match = re.search(
                r"mscb_?([1-4])(?:\.|$)",
                name,
                flags=re.IGNORECASE
            )

        if match is None:
            continue

        stage = int(match.group(1))

        if stage in gates:
            raise RuntimeError(
                f"Multiple candidates for MSCB{stage}. "
                "Specify GATE_NAMES manually."
            )

        gates[stage] = (name, param)

    if set(gates) != {1, 2, 3, 4}:
        raise RuntimeError(
            "Could not identify all four gates. "
            "Set GATE_NAMES using the printed parameter names."
        )

    return gates


# ============================================================
# EXTRACT LEARNED SOFTMAX WEIGHTS
# ============================================================

@torch.no_grad()
def extract_gate_weights(model, configuration):

    gates = detect_gate_parameters(model)

    rows = []

    for stage in range(1, 5):

        name, logits = gates[stage]

        logits = logits.detach().cpu().double().reshape(-1)

        if logits.numel() != 3:
            raise ValueError(f"Invalid gate shape: {name}")

        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite gate logits: {name}")

        weights = torch.softmax(logits, dim=0).numpy()

        w1, w3, w5 = weights

        dominant_index = int(np.argmax(weights))

        dominant_kernel = KERNEL_SIZES[dominant_index]

        # Positive margin indicates strict 5x5 dominance
        dominance_margin = w5 - max(w1, w3)

        rows.append({
            "Dataset": DATASET,
            "Configuration": configuration,
            "Stage": f"MSCB{stage}",
            "Stage_Index": stage,
            "Gate_Parameter": name,

            "Logit_1x1": logits[0].item(),
            "Logit_3x3": logits[1].item(),
            "Logit_5x5": logits[2].item(),

            "1x1": w1,
            "3x3": w3,
            "5x5": w5,

            "Dominant_Kernel": f"{dominant_kernel}x{dominant_kernel}",
            "5x5_Dominant": bool(dominance_margin > 0),
            "5x5_Dominance_Margin": dominance_margin,
            "5x5_Uniform_Deviation": w5 - 1 / 3,
        })

    return pd.DataFrame(rows)


# ============================================================
# VISUALIZATION
# ============================================================

def plot_gate_weights(results):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4),
        sharey=True
    )

    colors = ["#4477AA", "#EE9944", "#228833"]

    x = np.arange(4)
    width = 0.23

    for ax, configuration in zip(axes, CHECKPOINTS):

        df = results[
            results["Configuration"] == configuration
        ].sort_values("Stage_Index")

        for i, kernel in enumerate(["1x1", "3x3", "5x5"]):

            values = df[kernel].to_numpy() * 100

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=kernel,
                color=colors[i]
            )

            ax.bar_label(
                bars,
                fmt="%.1f",
                fontsize=8,
                padding=2
            )

        ax.axhline(
            100 / 3,
            color="gray",
            linestyle="--",
            linewidth=1,
            label="Uniform prior"
        )

        ax.set_title(configuration)
        ax.set_xticks(x)
        ax.set_xticklabels(
            ["MSCB1", "MSCB2", "MSCB3", "MSCB4"]
        )

        ax.set_xlabel("Decoder stage")
        ax.set_ylim(
            0,
            max(60, results[["1x1", "3x3", "5x5"]]
                .to_numpy().max() * 115)
        )

        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Softmax gating weight (%)")
    axes[1].legend(frameon=False)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "gate_comparison.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / "gate_comparison.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    if (
        Path(CHECKPOINTS["Pretrained"]).resolve()
        == Path(CHECKPOINTS["Scratch"]).resolve()
    ):
        raise ValueError("Provide two different checkpoints.")

    frames = []

    for configuration, checkpoint in CHECKPOINTS.items():

        print(f"\nLoading {configuration}: {checkpoint}")

        model = load_model(checkpoint)

        frame = extract_gate_weights(
            model,
            configuration
        )

        frames.append(frame)

        del model

    results = pd.concat(frames, ignore_index=True)

    results.to_csv(
        OUTPUT_DIR / "gate_weights.csv",
        index=False
    )

    # Comparative table
    comparison = results.pivot(
        index="Stage",
        columns="Configuration",
        values=["1x1", "3x3", "5x5"]
    )

    comparison.to_csv(
        OUTPUT_DIR / "gate_comparison.csv"
    )

    print("\n" + "=" * 70)
    print("ISIC2018: LEARNED SCALE WEIGHTS")
    print("=" * 70)

    print(
        results[
            [
                "Configuration",
                "Stage",
                "1x1",
                "3x3",
                "5x5",
                "Dominant_Kernel"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Deepest-stage analysis
    deep = results[
        results["Stage_Index"] == 4
    ].set_index("Configuration")

    pretrained_w5 = deep.loc["Pretrained", "5x5"]
    scratch_w5 = deep.loc["Scratch", "5x5"]

    delta = (scratch_w5 - pretrained_w5) * 100

    print("\n" + "=" * 70)
    print("DEEPEST-STAGE (MSCB4) ANALYSIS")
    print("=" * 70)

    print(f"Pretrained 5x5 weight: {pretrained_w5:.2%}")
    print(f"Scratch 5x5 weight:    {scratch_w5:.2%}")
    print(f"Difference:            {delta:+.2f} pp")

    print(
        "Pretrained dominance margin: "
        f"{deep.loc['Pretrained', '5x5_Dominance_Margin'] * 100:.2f} pp"
    )

    print(
        "Scratch dominance margin: "
        f"{deep.loc['Scratch', '5x5_Dominance_Margin'] * 100:.2f} pp"
    )

    if (
        deep.loc["Pretrained", "5x5_Dominant"]
        and deep.loc["Scratch", "5x5_Dominant"]
    ):
        conclusion = (
            "The deepest-stage 5x5 preference persists "
            "without encoder pretraining."
        )

    elif deep.loc["Pretrained", "5x5_Dominant"]:
        conclusion = (
            "The deepest-stage 5x5 preference does not "
            "persist without encoder pretraining."
        )

    else:
        conclusion = (
            "The pretrained checkpoint does not reproduce "
            "the reported deepest-stage 5x5 dominance."
        )

    print(f"\nConclusion: {conclusion}")

    (OUTPUT_DIR / "conclusion.txt").write_text(
        conclusion + "\n",
        encoding="utf-8"
    )

    plot_gate_weights(results)

    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
