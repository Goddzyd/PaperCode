import argparse
import math
import openpyxl
import torch


def get_args():
    parser = argparse.ArgumentParser(
        description="SARA: Semantic Anchor-Guided Reliable Multi-Granularity "
                    "Alignment for Cross-Modal Hashing."
    )

    parser.add_argument("--save-dir",     type=str, default="./result/default")
    parser.add_argument("--clip-path",    type=str, default="./ViT-B-32.pt",
                        help="Path to the pretrained CLIP weights.")
    parser.add_argument("--pretrained",   type=str, default="",
                        help="Optional path to a pretrained SARA checkpoint.")
    parser.add_argument("--dataset",      type=str, default="mirflckr25k",
                        choices=["coco", "mirflckr25k", "nuswide"])
    parser.add_argument("--index-file",   type=str, default="index.mat")
    parser.add_argument("--caption-file", type=str, default="caption.mat")
    parser.add_argument("--label-file",   type=str, default="label.mat")


    parser.add_argument("--output-dim",  type=int, default=16,
                        help="Hash code length B.")
    parser.add_argument("--numclass",    type=int, default=24,
                        help="Number of label categories C "
                             "(MIRFLICKR-25K: 24, NUS-WIDE: 21, MS COCO: 80).")
    parser.add_argument("--max-words",   type=int, default=32)
    parser.add_argument("--resolution",  type=int, default=224)

    parser.add_argument("--is-train",    action="store_true")
    parser.add_argument("--epochs",      type=int, default=30)
    parser.add_argument("--batch-size",  type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--query-num",   type=int, default=2000)
    parser.add_argument("--train-num",   type=int, default=5000)

    parser.add_argument("--lr",                 type=float, default=1e-3)
    parser.add_argument("--clip-lr",            type=float, default=1e-5)
    parser.add_argument("--lr-decay",           type=float, default=0.9)
    parser.add_argument("--lr-decay-freq",      type=int,   default=5)
    parser.add_argument("--weight-decay",       type=float, default=0.2)
    parser.add_argument("--warmup-proportion",  type=float, default=0.1,
                        help="Linear warmup proportion of total training steps.")

    parser.add_argument("--display-step", type=int, default=50)
    parser.add_argument("--seed",         type=int, default=1814)
    parser.add_argument("--hypseed",      type=int, default=0,
                        help="Seed for SARA anchor initialization.")

    parser.add_argument("--noise-ratio", type=float, default=0.0,
                        help="Training-label noise ratio in [0, 1].")
    parser.add_argument("--noise-mode",  type=str, default="sym",
                        choices=["sym", "asym"],
                        help="Symmetric or asymmetric label noise.")
    parser.add_argument("--noise-seed",  type=int, default=0,
                        help="Random seed for noisy-label generation.")
    parser.add_argument("--cooccur-source", type=str, default="train",
                        choices=["train", "file"],
                        help="Build the label co-occurrence graph from "
                             "(possibly noisy) training labels, or load a "
                             "precomputed .npy file.")

    parser.add_argument("--alpha", type=float, default=0.8,
                        help="Weight eta of the NegPair regularizer "
                             "in L_SA (Eq. 27).")

    parser.add_argument("--rcl-Ksub", type=int, default=7,
                        help="Number of pseudo-subclasses m used by LCPC, "
                             "FeRCA and CluRCA.")

    parser.add_argument("--rcl-tau1", type=float, default=0.05,
                        help="InfoNCE temperature tau_1 for FeRCA (Eq. 16).")
    parser.add_argument("--rcl-tau3", type=float, default=0.10,
                        help="InfoNCE temperature tau_2 for CluRCA (Eq. 19).")

    parser.add_argument("--lambda-inf", type=float, default=0.1,
                        help="Weight lambda of L_LMGRA in the total loss "
                             "(Eq. 28).")

    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return args

args = get_args()

try:
    workbook = openpyxl.load_workbook("./utils/codetable.xlsx", data_only=True)
    sheet = workbook.worksheets[0]
    row_index = args.output_dim + 1
    col_index = math.ceil(math.log(args.numclass, 2)) + 1
    threshold = sheet.cell(row=row_index, column=col_index).value
    if threshold is None:
        raise ValueError(
            f"codetable.xlsx has no entry at row {row_index}, col {col_index} "
            f"for (output_dim={args.output_dim}, numclass={args.numclass})."
        )
except Exception as e:
    raise RuntimeError(
        f"Failed to load the SAIS margin from ./utils/codetable.xlsx: {e}"
    )