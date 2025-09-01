from __future__ import annotations

import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset
import pandas as pd

class MinusMinMaxNormalization(object):
    """Normalizes a tensor between -1 and 1"""

    def __call__(self, image):
        return 2*((image - image.min()) / (image.max() - image.min())) -1 

class ResizeInterpolation(object):
  """ Interpolation  """
   
  def __init__(self, size: tuple, mode : str = 'trilinear', align_corners : bool = False):
      self.size = size
      self.mode = mode
      self.align_corners = align_corners

  def __call__(self,image : torch.Tensor) -> torch.Tensor:
    
    image  = image.unsqueeze(0)
    image = F.interpolate(image, size= self.size, mode= self.mode, align_corners= self.align_corners).squeeze(0)
    return image

class PredDataset(Dataset):
    def __init__(self, directory, tsv_dir, index_slices, suffix_1, suffix_2):
        self.directory = Path(directory)
        self.df = pd.read_csv(tsv_dir, sep="\t")
        self.suffix_1 = suffix_1  # modality identifier
        self.suffix_2 = suffix_2  # either "prediction" or "input"
        self.n_slices = len(index_slices)
        self.index_slices = index_slices

    def __len__(self):
        return len(self.df) * self.n_slices

    def __getitem__(self, idx):
        image_idx = idx // self.n_slices
        participant_id = self.df.loc[image_idx, "participant_id"]
        session_id = self.df.loc[image_idx, "session_id"]
        elem_idx = idx % self.n_slices
        slice_idx = 64 - 10 + elem_idx

        # Matches inference naming: *_slice_{slice}_{prediction|input}.pt
        image_path = (
            self.directory
            / f"{participant_id}_{session_id}_{self.suffix_1}_slice_{slice_idx}_{self.suffix_2}.pt"
        )
        image = torch.load(image_path)
        return image
