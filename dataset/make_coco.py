import os
import json
import argparse

import numpy as np
import scipy.io as scio


def make_index(jsonData: dict, indexDict: dict):

    result = []
    for name in indexDict:
        data = jsonData[name]
        middle_dict = {}
        for item in data:
            key = item[indexDict[name][0]]
            val = item[indexDict[name][1]]
            middle_dict.setdefault(key, []).append(val)
        result.append(middle_dict)
    return result


def check_file_exist(indexDict: dict, file_path: str):

    for key in list(indexDict.keys()):
        fname = indexDict[key][0]
        if not os.path.exists(os.path.join(file_path, fname)):
            indexDict.pop(key)
        else:
            indexDict[key] = os.path.join(file_path, fname)
    return indexDict


def chage_categories2numpy(category_ids: dict, data: dict):

    for item in data:
        class_item = [0] * len(category_ids)
        for class_id in data[item]:
            class_item[category_ids[class_id]] = 1
        data[item] = np.asarray(class_item)
    return data


def get_all_use_key(categoryDict: dict):
    return list(categoryDict.keys())


def remove_not_use(data: dict, used_key: list):
    for item in list(data.keys()):
        if item not in used_key:
            data.pop(item)
    return data


def merge_to_list(data: dict):

    keys = sorted(data.keys())
    return [data[k] for k in keys]


def process_split(jsonRoot: str, imageRoot: str, captionFile: str, instanceFile: str):

    with open(os.path.join(jsonRoot, captionFile), "r") as f:
        jsonData = json.load(f)
    indexDict_, captionDict = make_index(
        jsonData,
        {"images": ["id", "file_name"], "annotations": ["image_id", "caption"]},
    )
    indexDict_ = check_file_exist(indexDict_, imageRoot)

    with open(os.path.join(jsonRoot, instanceFile), "r") as f:
        jsonData = json.load(f)
    category_ids = {item["id"]: i for i, item in enumerate(jsonData["categories"])}
    categoryDict, cateIndexDict = make_index(
        jsonData,
        {"annotations": ["image_id", "category_id"], "images": ["id", "file_name"]},
    )
    categoryDict = chage_categories2numpy(category_ids, categoryDict)

    used_key = get_all_use_key(categoryDict)
    indexDict_ = remove_not_use(indexDict_, used_key)
    captionDict = remove_not_use(captionDict, used_key)
    cateIndexDict = remove_not_use(cateIndexDict, used_key)
    categoryDict = remove_not_use(categoryDict, used_key)

    indexList = merge_to_list(indexDict_)
    captionList = merge_to_list(captionDict)
    cateIndexList = merge_to_list(cateIndexDict)
    categoryList = merge_to_list(categoryDict)
    return indexList, captionList, cateIndexList, categoryList


def main():
    parser = argparse.ArgumentParser(description="Build COCO 2017 mat files for SARA.")
    parser.add_argument("--coco-dir", type=str, required=True,
                        help="Path to the COCO 2017 root directory.")
    parser.add_argument("--save-dir", type=str, default="./dataset/coco",
                        help="Directory to save index.mat, caption.mat, label.mat.")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    jsonRoot = os.path.join(args.coco_dir, "annotations")

    indexList, captionList, cateIndexList, categoryList = process_split(
        jsonRoot=jsonRoot,
        imageRoot=os.path.join(args.coco_dir, "train2017"),
        captionFile="captions_train2017.json",
        instanceFile="instances_train2017.json",
    )
    print(f"train split: {len(indexList)} samples")

    val_indexList, val_captionList, val_cateIndexList, val_categoryList = process_split(
        jsonRoot=jsonRoot,
        imageRoot=os.path.join(args.coco_dir, "val2017"),
        captionFile="captions_val2017.json",
        instanceFile="instances_val2017.json",
    )
    print(f"val split:   {len(val_indexList)} samples")

    indexList.extend(val_indexList)
    captionList.extend(val_captionList)
    cateIndexList.extend(val_cateIndexList)
    categoryList.extend(val_categoryList)
    print(f"total:       {len(indexList)} samples")

    scio.savemat(os.path.join(args.save_dir, "index.mat"),   {"index":    indexList})
    scio.savemat(os.path.join(args.save_dir, "caption.mat"), {"caption":  captionList})
    scio.savemat(os.path.join(args.save_dir, "label.mat"),   {"category": categoryList})
    print(f"finished. Saved to {args.save_dir}")


if __name__ == "__main__":
    main()