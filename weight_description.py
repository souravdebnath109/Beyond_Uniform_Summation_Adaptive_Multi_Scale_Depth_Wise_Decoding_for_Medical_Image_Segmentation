import torch

# ---------------------------------------------------------
# Set your checkpoint file path here
# ---------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/1_emcad_from_scratch_ISIC2018/1_emcad_from_scratch_ISIC2018_best.pth"
# Default kernel sizes used in EMCAD MSCB blocks
DEFAULT_KERNEL_SIZES = [1, 3, 5]


def main():
    print(f"Loading checkpoint directly from: {CHECKPOINT_PATH}")

    # Load on CPU (fully compatible with older PyTorch versions)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

    # Extract the state dict if wrapped inside common keys
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state_dict = checkpoint["model"]
        elif "net" in checkpoint and isinstance(checkpoint["net"], dict):
            state_dict = checkpoint["net"]
        else:
            state_dict = checkpoint
    elif hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict()
    else:
        raise TypeError(f"Unrecognized checkpoint format: {type(checkpoint)}")

    print("\n" + "=" * 80)
    print("EXTRACTED `scale_weights` FROM CHECKPOINT")
    print("=" * 80)

    found = False
    for key, val in state_dict.items():
        if "scale_weights" in key and isinstance(val, torch.Tensor):
            found = True
            raw_logits = val.float()
            softmax_weights = torch.softmax(raw_logits, dim=0).tolist()
            raw_logits_list = raw_logits.tolist()

            # Clean DDP 'module.' prefix if present
            clean_key = key.replace("module.", "")
            print(f"\nParameter: {clean_key}")
            print(f"{'Scale / Kernel':<18} | {'Raw Logit':<15} | {'Softmax Weight':<15}")
            print("-" * 55)

            for i, (logit, weight) in enumerate(zip(raw_logits_list, softmax_weights)):
                # If 3 weights, align with [1x1, 3x3, 5x5]
                label = f"Kernel {DEFAULT_KERNEL_SIZES[i]}x{DEFAULT_KERNEL_SIZES[i]}" if i < len(DEFAULT_KERNEL_SIZES) else f"Scale {i}"
                print(f"{label:<18} | {logit:<15.4f} | {weight:<15.4f}")

    if not found:
        print("\nNo parameters matching 'scale_weights' were found in this checkpoint.")
        print("Available keys containing 'weight':")
        for key in list(state_dict.keys())[:20]:
            print(f"  - {key}")
        if len(state_dict) > 20:
            print(f"  ... and {len(state_dict) - 20} more keys.")


if __name__ == "__main__":
    main()