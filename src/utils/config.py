from pydantic import BaseModel
from typing import Union, List, Tuple
from pathlib import Path

class TrainerOption(BaseModel):
    n_epochs : int
    batch_size : int
    output_results : Union[Path,str]
    current_epoch : int
    clip_grad_norm : float
    is_continous_loss : float
    data_loss: bool

class NetworkOption(BaseModel):
    dim : int
    channels : int
    dim_mults : List
    self_condition : bool
    resnet_block_groups : int
    attn_dim_head : int
    attn_heads : int
    n_block_klass : int

class BNFOption(BaseModel):
    dim : Tuple
    t_min : float
    x_min : float
    x_max : float
    sigma_1 : float
    noise : str

class OptimizerOption(BaseModel):
    lr : float
    weight_decay : float
    betas : tuple

class EMAOption(BaseModel):
    mu : float
