import numpy as np
import json
import time
import random

import sys
import torch as th
from torch.utils.data.dataset import Dataset

class VolumeDataset(Dataset):
    def __init__(self,volume,oversample=16):
        self.volume=volume
        self.vol_res=(th.max(volume,axis=0).values[:3]-th.min(volume,axis=0).values[:3]).to(th.int).tolist()
        self.n_voxels = volume.shape[0]
        self.vol_res_float = th.tensor([self.vol_res[0],self.vol_res[1],self.vol_res[2]],dtype=th.float)
        self.min_volume = th.tensor([th.min(volume,axis=0).values[3]],dtype=volume.dtype)
        self.max_volume = th.tensor([th.max(volume,axis=0).values[3]],dtype=volume.dtype)

        self.min_bb=th.min(volume,axis=0).values[:3]
        self.max_bb=th.max(volume,axis=0).values[:3]
        self.diag = self.max_bb-self.min_bb
        self.pos_eps = 1e-8
        self.diag_eps = self.diag*(1.0-2.0*self.pos_eps)
        self.max_dim = th.max(self.diag)
        self.scales = self.diag/(1e-9 if self.max_dim==0 else self.max_dim)

        self.full_tiling=volume[:,:3]
        self.actual_voxels=self.full_tiling.shape[0]
        self.oversample = oversample

    def __len__(self):
        return self.n_voxels
    
    def __getitem__(self, index):
        random_positions = self.volume[th.randint(self.actual_voxels,(self.oversample,))]
        denominator=self.max_bb-self.min_bb
        denominator=th.where(denominator==0, th.tensor(1e-9), denominator)
        normalized_positions = 2.0 * ( (random_positions[:,:3] - self.min_bb.unsqueeze(0)) / denominator.unsqueeze(0) ) - 1.0
        normalized_positions = self.scales.unsqueeze(0)*normalized_positions
        normalized_positions=th.cat([normalized_positions,random_positions[:,3].unsqueeze(-1)],dim=1)
        return random_positions, normalized_positions