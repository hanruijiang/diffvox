from torch import nn


class ParamPrediction(nn.Module):
    """Inference-only wrapper retaining the original checkpoint key prefix."""

    def __init__(self, predictor: nn.Module, condition: str = "wet"):
        super().__init__()
        if condition != "wet":
            raise ValueError("Only wet-conditioned regression is supported")
        self.predictor = predictor

    def forward(self, wet, dry=None):
        return self.predictor(wet)
