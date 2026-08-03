"""
Author: Andrew Lutsky
Date: Jul 30, 2026
"""

import torch
from torch import nn

init_dict = {"kaiming_uniform_": torch.nn.init.kaiming_uniform_}


class NPLM(nn.Module):
    """NPLM class"""

    def __init__(self, config):
        super().__init__()
        # Add one for unkown words.
        self.mat_c = torch.nn.Parameter(torch.empty(config["V"], config["m"]))
        self.mat_c = init_dict[config["initialization"]](self.mat_c)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear((config["n"] - 1) * config["m"], config["h"], bias=True),
            torch.nn.Tanh(),
            torch.nn.Linear(config["h"], config["V"], bias=False),
        )

        self.direct_connection = torch.nn.Linear(
            (config["n"] - 1) * config["m"], config["V"], bias=True
        )

    def forward(self, inp_seq):
        """ Forwards pass for NPLM model"""
        # Encode the input sequence
        y_hat = torch.matmul(inp_seq, self.mat_c)
        # Concatenate look up table feature representations of each word.
        # Should be (n-1)*m x 1
        y_hat = torch.flatten(y_hat, start_dim=1, end_dim=-1)

        # Feed Forward part
        y_new = self.feed_forward(y_hat) + self.direct_connection(y_hat)
        # Now apply softmax
        return y_new
