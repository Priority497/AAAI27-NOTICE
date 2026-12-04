import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

import datasets as datasets


def resolve_device(device_str):
    """
    根据 --device 解析运行设备。
    同时设置当前 CUDA device，避免模型内部残留的无编号 .cuda()
    默认跑到 cuda:0。
    """
    device = torch.device(device_str)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"--device 设置为 {device_str}，但当前环境 CUDA 不可用。"
            )

        device_index = device.index if device.index is not None else 0

        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"--device 设置为 {device_str}，"
                f"但当前只检测到 {torch.cuda.device_count()} 张可用 GPU。"
            )

        torch.cuda.set_device(device_index)

    return device


def stack_images_to_device(imgs, device):
    """
    将 Tensor / numpy array / 其他可转 tensor 的图片统一 stack 后移动到指定设备。
    """
    new_imgs = []

    for d in imgs:
        if isinstance(d, torch.Tensor):
            new_imgs.append(d.float())
        elif isinstance(d, np.ndarray):
            new_imgs.append(torch.from_numpy(d).float())
        else:
            new_imgs.append(torch.as_tensor(d, dtype=torch.float32))

    image_batch = torch.stack(new_imgs).float()
    image_batch = image_batch.to(
        device,
        non_blocking=(device.type == "cuda")
    )

    return image_batch


@torch.no_grad()
def test_cirr_submit_result(
    model,
    testset,
    save_dir,
    name,
    txt_processors,
    device,
    batch_size=16
):
    """
    Get CIRR test-set result and save prediction json files.
    """
    model = model.to(device)
    model.eval()

    # ==================== Query features ====================
    test_queries = testset.test_queries

    all_queries = []
    imgs = []
    mods = []
    pairid = []
    subset = []
    reference_name = []

    for i, data in enumerate(tqdm(test_queries, desc=f"Query features: {name}")):
        imgs.append(data["reference_data"])
        mods.append(data["mod"])
        pairid.append(data["pairid"])
        reference_name.append(data["reference_name"])
        subset.append(list(data["subset"]))

        if len(imgs) >= batch_size or i == len(test_queries) - 1:
            image_batch = stack_images_to_device(imgs, device)

            # 保持你原来的逻辑：mods 不经过 txt_processors
            query_features = model.extract_retrieval_compose(
                image_batch,
                mods
            )

            all_queries.append(
                query_features.detach().cpu().numpy()
            )

            imgs = []
            mods = []

    all_queries = np.concatenate(all_queries, axis=0)

    # ==================== Candidate target features ====================
    candidate_names = testset.test_name_list
    candidate_img = testset.test_img_data

    candidate_features = []
    imgs = []

    for i, img_data in enumerate(
        tqdm(candidate_img, desc=f"Target features: {name}")
    ):
        imgs.append(img_data)

        if len(imgs) >= batch_size or i == len(candidate_img) - 1:
            image_batch = stack_images_to_device(imgs, device)

            features = model.extract_retrieval_target(image_batch)

            candidate_features.append(
                features.detach().cpu().numpy()
            )

            imgs = []

    candidate_features = np.concatenate(candidate_features, axis=0)

    # ==================== Similarity computation ====================
    sims = np.matmul(all_queries, candidate_features)
    sims = sims.squeeze()
    sims = sims.max(-1)

    # 移除 reference image 本身
    for i, query in enumerate(test_queries):
        sims[i, candidate_names.index(query["reference_name"])] = -1e11

    sorted_inds = np.argsort(-sims, axis=-1)
    sorted_ind_names = np.array(candidate_names)[sorted_inds]

    # 再次保证 reference 不进入最终检索结果
    reference_name_array = np.array(reference_name)

    mask = (
        sorted_ind_names
        != np.repeat(
            reference_name_array,
            len(candidate_names)
        ).reshape(len(sorted_ind_names), -1)
    )

    sorted_ind_names = sorted_ind_names[mask].reshape(
        sorted_ind_names.shape[0],
        sorted_ind_names.shape[1] - 1
    )

    # ==================== Subset ranking ====================
    subset_array = np.array(subset)

    subset_mask = (
        sorted_ind_names[..., None] == subset_array[:, None, :]
    ).sum(-1).astype(bool)

    sorted_subset_names = sorted_ind_names[subset_mask].reshape(
        sorted_ind_names.shape[0],
        -1
    )

    # ==================== Build submission json ====================
    pairid_to_general_pred = {
        str(int(pair_id)): prediction[:50].tolist()
        for pair_id, prediction in zip(pairid, sorted_ind_names)
    }

    pairid_to_subset_pred = {
        str(int(pair_id)): prediction[:3].tolist()
        for pair_id, prediction in zip(pairid, sorted_subset_names)
    }

    general_submission = {
        "version": "rc2",
        "metric": "recall"
    }

    subset_submission = {
        "version": "rc2",
        "metric": "recall_subset"
    }

    general_submission.update(pairid_to_general_pred)
    subset_submission.update(pairid_to_subset_pred)

    os.makedirs(save_dir, exist_ok=True)

    general_output_path = os.path.join(
        save_dir,
        f"CIRR_pred_ranks_recall_{name}.json"
    )

    subset_output_path = os.path.join(
        save_dir,
        f"CIRR_pred_ranks_recall_subset_{name}.json"
    )

    print(f"Save CIRR general result to: {general_output_path}")
    with open(general_output_path, "w") as f:
        json.dump(general_submission, f, sort_keys=True)

    print(f"Save CIRR subset result to: {subset_output_path}")
    with open(subset_output_path, "w") as f:
        json.dump(subset_submission, f, sort_keys=True)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_dir",
        type=str,
        default="",
        help="Directory containing .pt checkpoints"
    )

    parser.add_argument(
        "--cirr_path",
        type=str,
        default="",
        help="Path of CIRR dataset"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Inference device, such as cuda:0, cuda:1 or cpu"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size used for feature extraction"
    )

    return parser.parse_args()


if __name__ == "__main__":
    from lavis.models import load_model_and_preprocess
    from data_utils import squarepad_transform, targetpad_transform

    args = parse_args()
    device = resolve_device(args.device)

    print("Arguments:")
    print(f"  model_dir: {args.model_dir}")
    print(f"  cirr_path: {args.cirr_path}")
    print(f"  device: {device}")
    print(f"  batch_size: {args.batch_size}")

    if not os.path.exists(args.model_dir):
        raise FileNotFoundError(
            f"Model directory does not exist: {args.model_dir}"
        )

    # ==================== Load text processor ====================
    blip_model_name = "Blip2QformerCir"
    backbone = "pretrain"

    processor_model, vis_processors, txt_processors = load_model_and_preprocess(
        name=blip_model_name,
        model_type=backbone,
        is_eval=False,
        device=str(device)
    )

    # 这里只需要 txt_processors，后面会重新加载 checkpoint 模型
    del processor_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ==================== Image preprocessing ====================
    transform = "targetpad"
    input_dim = 224
    target_ratio = 1.25

    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print("Square pad preprocess pipeline is used")

    elif transform == "targetpad":
        preprocess = targetpad_transform(target_ratio, input_dim)
        print(f"Target pad with target_ratio={target_ratio} preprocess pipeline is used")

    else:
        raise ValueError(
            "Preprocess transform should be in ['clip', 'squarepad', 'targetpad']"
        )

    # ==================== Dataset ====================
    testset = datasets.CIRR(
        path=args.cirr_path,
        transform=preprocess
    )

    model_dir = args.model_dir

    # ==================== Load and evaluate checkpoints ====================
    checkpoint_files = sorted(
        filename
        for filename in os.listdir(model_dir)
        if filename.endswith(".pt")
    )

    if len(checkpoint_files) == 0:
        raise FileNotFoundError(
            f"No .pt checkpoint found in directory: {model_dir}"
        )

    for checkpoint_file in checkpoint_files:
        checkpoint_name = os.path.splitext(checkpoint_file)[0]

        general_json = os.path.join(
            model_dir,
            f"CIRR_pred_ranks_recall_{checkpoint_name}.json"
        )

        subset_json = os.path.join(
            model_dir,
            f"CIRR_pred_ranks_recall_subset_{checkpoint_name}.json"
        )

        # 两个 submission json 都存在时，跳过该 checkpoint
        if os.path.exists(general_json) and os.path.exists(subset_json):
            print(f"{checkpoint_name} submission already exists, skip.")
            continue

        checkpoint_path = os.path.join(model_dir, checkpoint_file)
        print(f"Loading checkpoint: {checkpoint_path}")

        loaded_model = torch.load(
            checkpoint_path,
            map_location=device
        )

        if hasattr(loaded_model, "module"):
            loaded_model = loaded_model.module

        model = loaded_model.to(device)

        model.tokenizer = model.init_tokenizer()

        if model.tokenizer.pad_token is None:
            model.tokenizer.pad_token = "[PAD]"

        model.eval()

        print(f"{checkpoint_name} start")

        test_cirr_submit_result(
            model=model,
            save_dir=model_dir,
            testset=testset,
            batch_size=args.batch_size,
            name=checkpoint_name,
            txt_processors=txt_processors,
            device=device
        )

        print(f"{checkpoint_name} end")

        del model
        del loaded_model

        if device.type == "cuda":
            torch.cuda.empty_cache()