from torch import nn


class ParamPrediction(nn.Module):
    """Predict FX parameters from reference audio."""

    def __init__(self, predictor: nn.Module, condition: str = "wet"):
        super().__init__()
        if condition != "wet":
            raise ValueError("Only wet-conditioned regression is supported")
        self.predictor = predictor

    def forward(self, wet):
        return self.predictor(wet)
