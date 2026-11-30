import torch
from torch import nn
from functools import reduce
from typing import List
from torchaudio.transforms import MelSpectrogram


class LogMelSpectrogram(MelSpectrogram):
    def forward(self, waveform):
        return super().forward(waveform).add(1e-8).log()


class LightningSequential(nn.Sequential):
    def __init__(self, modules: List[nn.Module]):
        super().__init__(*modules)

    def forward(self, *args):
        return reduce(lambda x, f: f(*x) if isinstance(x, tuple) else f(x), self, args)
