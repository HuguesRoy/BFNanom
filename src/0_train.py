import torch
from pathlib import Path
import os
import toml
import argparse
import json

# dataset modules
from torchvision import transforms
from clinicadl.utils.caps_dataset.caps_dataset_refactoring.caps_dataset import (
    CapsDatasetSlice_hr,
)
from torch.utils.data import DataLoader
from utils import EMA, MinusMinMaxNormalization, ResizeInterpolation

# config utils
from utils import NetworkOption, BNFOption, OptimizerOption, EMAOption, TrainerOption

# model and network
from model.bfn import BFN_model
from model.network import Unet

# trainer module
from trainer import bfn_trainer


def train(args):
    # Loading caps dir/ preprocessing json / train tsv / val tsv
    caps_directory = Path(args.caps_path)
    pet_preprocessing_json = Path(args.preprocessing_path)
    tsv_training = Path(args.train_tsv)
    tsv_validation = Path(args.validation_tsv)

    output_folder = os.path.dirname(args.toml_path)

    with open(args.toml_path, "r") as f:
        config = toml.load(f)

    train_opts_toml = config["Training"]

    confingNetwork = NetworkOption.parse_obj(config["Network"])
    configBFN = BNFOption.parse_obj(config["BNF_network"])
    configOptimizer = OptimizerOption.parse_obj(config["Optimizer"])
    configEMA = EMAOption.parse_obj(config["EMA"])

    if args.training == "train":
        print("Starting fresh training")
        config_trainer = TrainerOption(
            n_epochs=train_opts_toml["n_epochs"],
            batch_size=train_opts_toml["batch_size"],
            clip_grad_norm=train_opts_toml["clip_grad_norm"],
            is_continous_loss=train_opts_toml["is_continous_loss"],
            data_loss=train_opts_toml["data_loss"],
            output_results=output_folder,
            current_epoch=0,
        )
    else:  # resume_training
        f = open(os.path.join(output_folder, "checkpoint", "training_params.json"))
        epoch_info = json.load(f)
        current_epoch = epoch_info["current_epoch"]
        config_trainer = TrainerOption(
            n_epochs=train_opts_toml["n_epochs"],
            batch_size=train_opts_toml["batch_size"],
            clip_grad_norm=train_opts_toml["clip_grad_norm"],
            is_continous_loss=train_opts_toml["is_continous_loss"],
            data_loss=train_opts_toml["data_loss"],
            output_results=output_folder,
            current_epoch=current_epoch,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    indexes = list(range(64 - 10, 64 + 10))

    transforms_pet = transforms.Compose(
        [
            ResizeInterpolation((128, 128, 128)),
            MinusMinMaxNormalization(),
        ]
    )

    train_data = CapsDatasetSlice_hr(
        caps_directory,
        tsv_training,
        pet_preprocessing_json,
        indexes,
        train_transformations=transforms_pet,
    )

    validation_data = CapsDatasetSlice_hr(
        caps_directory,
        tsv_validation,
        pet_preprocessing_json,
        indexes,
        train_transformations=transforms_pet,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=config_trainer.batch_size,
        num_workers=10,
        shuffle=True,
        pin_memory=True,
        prefetch_factor=4,
    )

    val_loader = DataLoader(
        validation_data,
        batch_size=config_trainer.batch_size,
        num_workers=10,
        shuffle=False,
        pin_memory=True,
    )

    # Create the UNet
    net = Unet(**confingNetwork.dict())

    # Create the Bayesian Flow Network
    model = BFN_model(net=net, device_str=device, **configBFN.dict())

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: ", pytorch_total_params)

    # Setup training
    ema = EMA(**configEMA.dict())
    opt = torch.optim.AdamW(model.parameters(), **configOptimizer.dict())

    if args.training == "resume_training":
        export_model_path = os.path.join(
            output_folder, "checkpoint", "bfn_model.pth.tar"
        )
        export_opt_path = os.path.join(output_folder, "checkpoint", "bfn_optim.pth.tar")
        export_ema_path = os.path.join(output_folder, "checkpoint", "bfn_ema.pth.tar")

        model.load_state_dict(torch.load(export_model_path, weights_only=True))
        opt.load_state_dict(torch.load(export_opt_path, weights_only=True))
        ema.load_state_dict(torch.load(export_ema_path, weights_only=True))

    ema.register(model)

    trainer = bfn_trainer(model, opts_training=config_trainer)
    trainer.train(
        TrainLoader=train_loader, optimizer=opt, ValLoader=val_loader, ema=ema
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PET Anom detection using BFN")

    parser.add_argument("caps_path", help="path to the caps dir")
    parser.add_argument("preprocessing_path", help="path containing the preprocessing json")
    parser.add_argument("train_tsv", help="path to the preprocessing json")
    parser.add_argument("validation_tsv", help="path to the validation tsv")
    parser.add_argument("toml_path", help="Experiment folder containing the toml config")
    parser.add_argument(
        "training",
        help="Name of the type of the model used",
        default="train",
        type=str,
        choices=["train", "resume_training"],
    )

    args = parser.parse_args()
    train(args)
