import torch
import argparse
import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import StackDataset, DataLoader

# utils
from utils import PredDataset

# evaluation metrics
from eval import (
    PSNR,
    SSIM,
    ROC_AUC,
    AUC_score,
    AP_score,
    dice_coeff,
    precision,
    recall,
    IoU,
)

# ---- constants ----
suffix_1_gt = "trc-18FFDG_rec-uniform_pet_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_suvr-cerebellumPons2_pet"
suffix_2_gt = "input"

suffix_1_anom = "trc-18FFDG_rec-uniform_pet_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_suvr-cerebellumPons2_pat-ad_deg-30_pet"
suffix_2_anom = "input"

suffix_2_pred = "prediction"


# dataset slice indices
index_slices = list(range(64 - 10, 64 + 10))


def compute_gt_metric(image_dir_path, tsv_path, gt_path, tsv_name=None):
    for part in image_dir_path.parts:
        if part == "prediction":
            prediction_path = Path(
                *image_dir_path.parts[: image_dir_path.parts.index(part) + 1]
            )
            break

    metric_path = prediction_path / "metrics"
    os.makedirs(metric_path, exist_ok=True)

    gt_dataset = PredDataset(
        gt_path, tsv_path, index_slices, suffix_1_gt, suffix_2_gt
    )
    pred_dataset = PredDataset(
        image_dir_path, tsv_path, index_slices, suffix_1_gt, suffix_2_pred
    )
    stacked_dataset = StackDataset(gt_dataset, pred_dataset)
    stack_loader = DataLoader(stacked_dataset, batch_size=1, num_workers=2)

    mse_gt, psnr_gt, ssim_gt = [], [], []

    for _, (gt_image, prediction_image) in tqdm(enumerate(stack_loader)):
        mse_gt.append((gt_image - prediction_image).square().mean().numpy())
        psnr_gt.append(PSNR(gt_image, prediction_image))
        ssim_gt.append(SSIM(gt_image.squeeze(), prediction_image.squeeze()))

    sample_metrics = pd.DataFrame({"MSE": mse_gt, "PSNR": psnr_gt, "SSIM": ssim_gt})

    if tsv_name:
        sample_metrics.to_csv(
            metric_path / f"sample_metrics_{tsv_name}.tsv", sep="\t", index=False
        )
    else:
        sample_metrics.to_csv(metric_path / "sample_metrics.tsv", sep="\t", index=False)

    mean_metrics_per_subject = sample_metrics.groupby(sample_metrics.index // 20).mean(
        0
    )
    mean_values, std_values = (
        mean_metrics_per_subject.mean().values,
        mean_metrics_per_subject.std().values,
    )
    combined_values = np.concatenate((mean_values, std_values))

    columns = ["MSE_mean", "PSNR_mean", "SSIM_mean", "MSE_std", "PSNR_std", "SSIM_std"]
    global_metrics = pd.DataFrame([combined_values.tolist()], columns=columns)

    if tsv_name:
        global_metrics.to_csv(
            metric_path / f"test_metrics_{tsv_name}.tsv", sep="\t", index=False
        )
    else:
        global_metrics.to_csv(metric_path / "test_metrics.tsv", sep="\t", index=False)

    print(f"[GT] Metrics saved under: {metric_path}")


def compute_anom_metric(image_dir_path, tsv_path, gt_path, anom_path, tsv_name=None):
    for part in image_dir_path.parts:
        if part == "prediction":
            prediction_path = Path(
                *image_dir_path.parts[: image_dir_path.parts.index(part) + 1]
            )
            break

    metric_path = prediction_path / "metrics"
    os.makedirs(metric_path, exist_ok=True)

    gt_dataset = PredDataset(
        gt_path, tsv_path, index_slices, suffix_1_gt, suffix_2_gt
    )
    anom_dataset = PredDataset(
        anom_path, tsv_path, index_slices, suffix_1_anom, suffix_2_anom
    )
    pred_dataset = PredDataset(
        image_dir_path, tsv_path, index_slices, suffix_1_anom, suffix_2_pred
    )

    stacked_dataset = StackDataset(gt_dataset, anom_dataset, pred_dataset)
    stack_loader = DataLoader(stacked_dataset, batch_size=1, num_workers=6)

    dice_data, iou, precisions, recalls, AUC_scores, AP_scores = [], [], [], [], [], []

    for _, (gt_image, anom_image, prediction_image) in tqdm(enumerate(stack_loader)):
        mask = (gt_image - anom_image).square() > 0.05

        mse = (anom_image - prediction_image).square()
        mse[gt_image < -0.8] = 0 # removing background  

        AP_scores.append(AP_score(mask.to(torch.uint8), mse))
        fpr_simplex, tpr_simplex, _ = ROC_AUC(mask.to(torch.uint8), mse)
        AUC_scores.append(AUC_score(fpr_simplex, tpr_simplex))

        mse = (mse > 0.05).float()
        iou.append(IoU(mask, mse))
        precisions.append(precision(mask, mse).numpy())
        recalls.append(recall(mask, mse).numpy())
        dice_data.append(dice_coeff(anom_image, prediction_image, mask, mse=mse).item())

    metrics = {
        "DICE": dice_data,
        "IoU": iou,
        "Precision": precisions,
        "recall": recalls,
        "AUC score": AUC_scores,
        "AP score": AP_scores,
    }
    sample_metrics = pd.DataFrame(metrics)

    if tsv_name:
        sample_metrics.to_csv(
            metric_path / f"sample_metric_anom_{tsv_name}.tsv", sep="\t", index=False
        )
    else:
        sample_metrics.to_csv(
            metric_path / "sample_metric_anom.tsv", sep="\t", index=False
        )

    mean_metrics_per_subject = sample_metrics.groupby(sample_metrics.index // 20).mean(
        0
    )
    mean_values, std_values = (
        mean_metrics_per_subject.mean().values,
        mean_metrics_per_subject.std().values,
    )
    combined_values = np.concatenate((mean_values, std_values))

    columns = [
        "DICE_mean",
        "IoU_mean",
        "Precision_mean",
        "Recall_mean",
        "AUC_mean",
        "AP_mean",
        "DICE_std",
        "IoU_std",
        "Precision_std",
        "Recall_std",
        "AUC_std",
        "AP_std",
    ]
    global_metrics = pd.DataFrame([combined_values.tolist()], columns=columns)

    if tsv_name:
        global_metrics.to_csv(
            metric_path / f"test_metrics_anom_{tsv_name}.tsv", sep="\t", index=False
        )
    else:
        global_metrics.to_csv(
            metric_path / "test_metrics_anom.tsv", sep="\t", index=False
        )

    print(f"[ANOM] Metrics saved under: {metric_path}")


def run_evaluation(args):
    image_dir = Path(args.image_dir)
    tsv_path = Path(args.tsv_path)
    gt_path = Path(args.gt_path)
    anom_path = Path(args.anom_path)

    if args.mode == "gt":
        compute_gt_metric(image_dir, tsv_path, gt_path, args.tsv_name)
    elif args.mode == "anom":
        compute_anom_metric(image_dir, tsv_path, gt_path, anom_path, args.tsv_name)
    else:
        raise ValueError("mode must be 'gt' or 'anom'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluation metrics for PET anomaly detection"
    )

    parser.add_argument("image_dir", help="Path to prediction folder")
    parser.add_argument("tsv_path", help="Path to TSV file")
    parser.add_argument("gt_path", help="Path to ground truth images")
    parser.add_argument("anom_path", help="Path to anomaly images")
    parser.add_argument(
        "--mode", choices=["gt", "anom"], default="gt", help="Evaluation mode"
    )
    parser.add_argument(
        "--tsv_name", default=None, help="Optional TSV name suffix for outputs"
    )

    args = parser.parse_args()
    run_evaluation(args)
