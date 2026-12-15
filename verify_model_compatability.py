import inspect
import torch

from lib.network_v1 import EMCADNet as BaselineNet
from lib.network_v2 import EMCADNet as ProposedNet


# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_CHECKPOINT = (
    "./checkpoints/1_emcad_from_pretrained_ISIC2018/"
    "1_emcad_from_pretrained_ISIC2018_best.pth"
)

PROPOSED_CHECKPOINT = (
    "./checkpoints/1_emcad_from_scratch_ISIC2018/"
    "1_emcad_from_scratch_ISIC2018_best.pth"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# MODEL VERIFICATION
# ============================================================

def verify_model(name, network, checkpoint, expected_params):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    model = network(
        num_classes=1,
        kernel_sizes=[1, 3, 5],
        expansion_factor=2,
        dw_parallel=True,
        add=True,
        lgag_ks=3,
        activation="relu6",
        encoder="pvt_v2_b0",
        pretrain=False
    )

    # 1. Verify source files
    print("\n[1] Source files")
    print("Network:", inspect.getfile(network))
    print("Decoder:", inspect.getfile(type(model.decoder)))
    print("MSCB:", inspect.getfile(type(model.decoder.mscb4[0])))

    # 2. Verify parameter counts
    print("\n[2] Parameter counts")

    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.backbone.parameters())
    decoder = sum(p.numel() for p in model.decoder.parameters())

    print(f"Backbone: {backbone:,}")
    print(f"Decoder:  {decoder:,}")
    print(f"Total:    {total:,}")
    print(f"Expected: {expected_params:,}")
    print("Status:", "PASS" if total == expected_params else "FAIL")

    # 3. Verify adaptive parameters
    print("\n[3] Adaptive scale parameters")

    adaptive = {
        k: v for k, v in model.named_parameters()
        if "scale_weights" in k
    }

    for key, value in adaptive.items():
        print(key, tuple(value.shape))

    print("Adaptive parameter count:",
          sum(p.numel() for p in adaptive.values()))

    # 4. Load checkpoint
    print("\n[4] Checkpoint verification")

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break

    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}

    model_state = model.state_dict()

    # Remove only unexpected profiling buffers
    state = {
        k: v for k, v in state.items()
        if not (
            k.split(".")[-1] in {"total_ops", "total_params"}
            and k not in model_state
        )
    }

    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))

    mismatched = [
        k for k in model_state.keys() & state.keys()
        if model_state[k].shape != state[k].shape
    ]

    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)
    print("Shape mismatches:", mismatched)

    if missing or unexpected or mismatched:
        print("\nCheckpoint compatibility: FAIL")
        return False

    model.load_state_dict(state, strict=True)
    print("Checkpoint compatibility: PASS")

    # 5. Verify learned adaptive weights
    print("\n[5] Learned scale weights")

    for key, param in model.named_parameters():
        if "scale_weights" in key:
            logits = param.detach().cpu()
            weights = torch.softmax(logits, dim=0)

            print(f"\n{key}")
            print("Logits:", logits.tolist())
            print("Normalized weights:", weights.tolist())
            print("Preferred kernel:",
                  [1, 3, 5][weights.argmax().item()])

    # 6. Verify forward propagation
    print("\n[6] Forward propagation")

    model = model.to(DEVICE).eval()
    x = torch.randn(1, 3, 352, 352, device=DEVICE)

    with torch.inference_mode():
        outputs = model(x)

    valid = isinstance(outputs, (list, tuple)) and len(outputs) == 4

    if valid:
        for i, output in enumerate(outputs):
            finite = torch.isfinite(output).all().item()
            print(f"Output {i + 1}: {tuple(output.shape)}"
                  f" | Finite: {finite}")

            valid = valid and finite
            valid = valid and tuple(output.shape) == (1, 1, 352, 352)

    print("Forward propagation:", "PASS" if valid else "FAIL")

    return valid and total == expected_params


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    baseline_ok = verify_model(
        "BASELINE MODEL",
        BaselineNet,
        BASELINE_CHECKPOINT,
        expected_params=3916795
    )

    proposed_ok = verify_model(
        "PROPOSED MODEL",
        ProposedNet,
        PROPOSED_CHECKPOINT,
        expected_params=3916807
    )

    print("\n" + "=" * 70)
    print("FINAL VERIFICATION")
    print("=" * 70)

    print("Baseline:", "PASS" if baseline_ok else "FAIL")
    print("Proposed:", "PASS" if proposed_ok else "FAIL")
    print("Overall:", "PASS" if baseline_ok and proposed_ok else "FAIL")