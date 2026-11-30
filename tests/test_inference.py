import json
import unittest

import torch
from hydra.utils import instantiate
import yaml

from inference import ROOT, SAMPLE_RATE, parameter_state, reference_chunks


class InferenceTests(unittest.TestCase):
    def test_parameter_layout_matches_fx(self):
        layout = json.loads((ROOT / "presets/parameter_layout.json").read_text())
        with (ROOT / "presets/fx_config.yaml").open() as f:
            fx = instantiate(yaml.safe_load(f)["model"])
        vector = torch.arange(130, dtype=torch.float32)
        state = parameter_state(vector, layout)
        self.assertEqual(set(state), set(dict(fx.named_parameters())))
        for name, param in fx.named_parameters():
            self.assertEqual(state[name].shape, param.shape)
        matrix = next(v for k, v in state.items() if "U.original" in k)
        self.assertEqual(torch.count_nonzero(matrix.tril()).item(), 0)

    def test_reference_chunks(self):
        wet = torch.full((2, 4 * SAMPLE_RATE), 0.1)
        self.assertEqual(reference_chunks(wet, 2).shape, (1, 2, 2 * SAMPLE_RATE))
        with self.assertRaises(ValueError):
            reference_chunks(torch.zeros_like(wet), 2)


if __name__ == "__main__":
    unittest.main()
