import os
import argparse

import numpy as np
import scipy.io as scio


def read_caption_file(path: str) -> str:

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [line.strip() for line in f]
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1", errors="ignore") as f:
            lines = [line.strip() for line in f]
    return " ".join(lines).strip()


def main():
    parser = argparse.ArgumentParser(description="Build MIRFLICKR-25K mat files for SARA.")
    parser.add_argument("--root-dir", type=str, required=True,
                        help="Path to the MIRFLICKR-25K root directory.")
    parser.add_argument("--save-dir", type=str, default="./dataset/mirflckr25k",
                        help="Directory to save index.mat, caption.mat, label.mat.")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    annot_path  = os.path.join(args.root_dir, "mirflickr25k_annotations_v080")
    image_path  = os.path.join(args.root_dir, "mirflickr")
    tags_path   = os.path.join(args.root_dir, "mirflickr", "meta", "tags")

    file_list = [
        item for item in os.listdir(annot_path)
        if "_r1" not in item and "README" not in item
    ]
    print(f"class num: {len(file_list)}")

    class_index = {item: i for i, item in enumerate(file_list)}

    label_dict = {}
    for cls_file in file_list:
        with open(os.path.join(annot_path, cls_file), "r") as f:
            for line in f:
                img_id = line.strip()
                if img_id not in label_dict:
                    label_dict[img_id] = np.zeros(len(file_list))
                label_dict[img_id][class_index[cls_file]] = 1
    print(f"labels created: {len(label_dict)}")

    keys = sorted(label_dict.keys())
    labels = [label_dict[k] for k in keys]

    index = [os.path.join(image_path, "im" + k + ".jpg") for k in keys]
    print(f"index created:  {len(index)}")

    captions_dict = {}
    for fname in os.listdir(tags_path):
        img_id = fname.split(".")[0].replace("tags", "")
        captions_dict[img_id] = read_caption_file(os.path.join(tags_path, fname))

    captions = [[captions_dict[k]] for k in keys]
    print(f"captions created: {len(captions)}")

    scio.savemat(os.path.join(args.save_dir, "index.mat"),   {"index":    index})
    scio.savemat(os.path.join(args.save_dir, "caption.mat"), {"caption":  captions})
    scio.savemat(os.path.join(args.save_dir, "label.mat"),   {"category": labels})
    print(f"finished. Saved to {args.save_dir}")


if __name__ == "__main__":
    main()