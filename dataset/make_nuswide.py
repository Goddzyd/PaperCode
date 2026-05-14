import os
import argparse

import numpy as np
import scipy.io as scio


def main():
    parser = argparse.ArgumentParser(description="Build NUS-WIDE mat/txt files for SARA.")
    parser.add_argument("--root-dir",  type=str, required=True,
                        help="Path to the NUS-WIDE root directory.")
    parser.add_argument("--image-dir", type=str, default=None,
                        help="Directory of NUS-WIDE images (default: <root-dir>/Flickr).")
    parser.add_argument("--save-dir",  type=str, default="./dataset/nuswide",
                        help="Directory to save index.mat, label.mat, caption.txt.")
    args = parser.parse_args()

    image_dir = args.image_dir or os.path.join(args.root_dir, "Flickr")
    os.makedirs(args.save_dir, exist_ok=True)

    imageListFile  = os.path.join(args.root_dir, "ImageList",   "ImageList.txt")
    labelPath      = os.path.join(args.root_dir, "Groundtruth", "AllLabels")
    textFile       = os.path.join(args.root_dir, "NUS_WID_Tags", "All_Tags.txt")
    usedLabelFile  = os.path.join(args.root_dir, "Groundtruth", "used_label.txt")
    notUsedIdFile  = os.path.join(args.root_dir, "Groundtruth", "not_used_id.txt")

    with open(imageListFile, "r") as f:
        indexs = [os.path.join(image_dir, item.strip().replace("\\", "/"))
                  for item in f.readlines()]
    print(f"indexs length:  {len(indexs)}")

    captions = []
    with open(textFile, "r", encoding="utf-8") as f:
        for line in f:
            if len(line.strip()) == 0:
                print("warning: empty line encountered in All_Tags.txt")
                continue
            caption = " ".join(line.split()[1:]).strip()
            if len(caption) == 0:
                caption = "123456"
            captions.append(caption)
    print(f"captions length: {len(captions)}")

    with open(usedLabelFile, encoding="utf-8") as f:
        label_lists = [item.strip() for item in f.readlines()]
    class_index = {item: i for i, item in enumerate(label_lists)}

    labels = np.zeros([len(indexs), len(class_index)], dtype=np.int8)
    for cls_file in label_lists:
        with open(os.path.join(labelPath, cls_file), "r") as f:
            data = f.readlines()
        for i, val in enumerate(data):
            labels[i][class_index[cls_file]] = 1 if val.strip() == "1" else 0
    print(f"labels sum:      {labels.sum()}")

    with open(notUsedIdFile, encoding="utf-8") as f:
        not_used_id = [int(int(item.strip()) - 2) for item in f.readlines()]

    keep_ind = list(range(len(indexs)))
    for item in not_used_id:
        keep_ind.remove(item)
        indexs[item] = ""
        captions[item] = ""
    indexs   = [item for item in indexs   if item != ""]
    captions = [item for item in captions if item != ""]
    labels   = labels[np.asarray(keep_ind)]

    print(f"indexs length:   {len(indexs)}")
    print(f"captions length: {len(captions)}")
    print(f"labels shape:    {labels.shape}")

    scio.savemat(os.path.join(args.save_dir, "index.mat"), {"index":    indexs})
    scio.savemat(os.path.join(args.save_dir, "label.mat"), {"category": labels})

    caption_lines = [item + "\n" for item in captions]
    with open(os.path.join(args.save_dir, "caption.txt"), "w", encoding="utf-8") as f:
        f.writelines(caption_lines)
    print(f"finished. Saved to {args.save_dir}")


if __name__ == "__main__":
    main()