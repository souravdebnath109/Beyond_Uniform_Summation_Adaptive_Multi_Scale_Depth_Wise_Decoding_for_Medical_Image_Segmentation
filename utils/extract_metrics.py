import re
import csv

# ============================================================
# CONFIGURATION
# ============================================================

# Add as many log files as you want here.
# Files will be processed in this exact order.
input_files = [
    "logs/train_log_ETIS_pvt_v2_b0_EMCAD_v2_lr0.0001_kernel_sizes_1_3_5_dw_parallel_add_lgag_ks_3_ef2_act_mscb_relu6_bs8_cas_lr0.0001_e200_augTrue_run1_t141441.log"
]

output_file = "metrics/1_EMCAD_v2_lr0.0001_ETIS.csv"


# ============================================================
# REGEX
# ============================================================

# Matches lines like:
# Epoch: 1, Dataset: test, Dice: 0.6178, IoU: 0.5153
pattern = re.compile(
    r"Epoch:\s*(\d+),\s*Dataset:\s*(test|val),\s*"
    r"Dice:\s*([0-9.]+),\s*IoU:\s*([0-9.]+)"
)


# ============================================================
# READ FILES
# ============================================================

all_rows = []

for input_file in input_files:

    print(f"Processing: {input_file}")

    # Metrics for the current file
    data = {}

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:

            match = pattern.search(line)

            if not match:
                continue

            epoch = int(match.group(1))
            dataset = match.group(2)
            dice = float(match.group(3))
            iou = float(match.group(4))

            if epoch not in data:
                data[epoch] = {}

            data[epoch][dataset] = {
                "dice": dice,
                "iou": iou
            }

    # Append epochs from this file
    for epoch in sorted(data):

        val = data[epoch].get("val", {})
        test = data[epoch].get("test", {})

        all_rows.append([
            epoch,
            val.get("dice", ""),
            test.get("dice", ""),
            val.get("iou", ""),
            test.get("iou", "")
        ])


# ============================================================
# WRITE CSV
# ============================================================

with open(output_file, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "val_dice",
        "test_dice",
        "val_iou",
        "test_iou"
    ])

    writer.writerows(all_rows)


print(f"\nDone! CSV saved to: {output_file}")
print(f"Total rows written: {len(all_rows)}")