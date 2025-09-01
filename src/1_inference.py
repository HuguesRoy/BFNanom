import torch
from pathlib import Path
import os
import toml
import argparse
import sys

# dataset modules
from torchvision import transforms
from clinicadl.utils.caps_dataset.caps_dataset_refactoring.caps_dataset import (
    CapsDatasetSlice_hr,
)
from torch.utils.data import DataLoader
from utils import MinusMinMaxNormalization, ResizeInterpolation

# config utils
from utils import NetworkOption, BNFOption

# model and network
from model.bfn import BFN_model
from model.network import Unet

def run_inference(args):
    """
    Runs inference on a CAPS test set using a trained BFN_model model.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Paths
    toml_path = Path(args.toml_path)
    output_folder = Path(os.path.dirname(toml_path))
    caps_directory = Path(args.caps_dir)
    pet_preprocessing_json = Path(args.preprocessing_dir)
    tsv_dir = Path(args.tsv_dir)
    tsv_test = tsv_dir / "test_baseline.tsv"  

    # Load config
    with open(toml_path, "r") as f:
        config = toml.load(f)

   
    confingNetwork = NetworkOption.parse_obj(config["Network"])
    configBFN = BNFOption.parse_obj(config["BNF_network"])
    

    # Indices / transforms
    indexes = list(range(64 - 10, 64 + 10))
    transforms_pet = transforms.Compose(
        [
            ResizeInterpolation((128, 128, 128)),
            MinusMinMaxNormalization(),
        ]
    )

    # Dataset / loader
    test_data = CapsDatasetSlice_hr(
        caps_directory,
        tsv_test,
        pet_preprocessing_json,
        indexes,
        train_transformations=transforms_pet,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=1,
        num_workers=3,
        shuffle=False,
        pin_memory=True,
        prefetch_factor=5,
    )

    # Build model
    net = Unet(**confingNetwork.dict())
    model = BFN_model(net=net, device_str=device, **configBFN.dict())
    model = model.to(device)

    # Load weights (EMA weights in your script)
    ema_ckpt = output_folder / "checkpoint" / "bfn_ema.pth.tar"
    state_dict = torch.load(ema_ckpt, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # Params count
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters:", pytorch_total_params)

    # Output dirs
    output_caps = output_folder /  args.caps_name / "prediction"

    input_caps = output_folder / args.caps_name / "inputs" 

    os.makedirs(output_caps, exist_ok=True)
    os.makedirs(input_caps, exist_ok=True)

    # Inference loop
    for batch_idx, data in enumerate(test_loader):
        with torch.no_grad():
            x = data["image"].to(device)
            x_pred = model.inference(x)

            # Save per-slice predictions
            for i in range(x.shape[0]):
                # derive filename from original path + slice index
                src_path = data["image_path"][i]
                if isinstance(src_path, (list, tuple)):
                    src_path = src_path[0]
                src_name = (
                    str(src_path)
                    .split("/")[-1]
                    .replace(".pt", f"_slice_{data['slice_index'][i]}_prediction.pt")
                )
                torch.save(x_pred[i].cpu(), output_caps / src_name)

                input_name = (
                    str(src_path)
                    .split("/")[-1]
                    .replace(".pt", f"_slice_{data['slice_index'][i]}_input.pt")
                )

                torch.save(x[i].cpu(), input_caps / input_name)

        sys.stdout.write("\r[Batch %d/%d] " % (batch_idx + 1, len(test_loader)))
        sys.stdout.flush()

    print("\nInference completed. Saved predictions to:", output_caps)
    print("\nInference completed. Saved inputs to:", input_caps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PET Anomaly Detection Inference with BFN"
    )
    parser.add_argument("toml_path", help="Experiment folder containing the toml config")
    parser.add_argument("caps_dir", help="CAPS folder containing the data")
    parser.add_argument(
        "tsv_dir", help="Folder containing the training/validation/test TSVs"
    )
    parser.add_argument(
        "preprocessing_dir", help="Folder containing the preprocessing JSON"
    )
    parser.add_argument(
        "caps_name", help="Name of the output task 'gt, abnormal' etc"
    )

    args = parser.parse_args()
    run_inference(args)
