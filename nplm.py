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
        self.config = config
        self.mat_c = torch.nn.Parameter(torch.empty(config["V"], config["m"]))
        self.mat_c = init_dict[config["initialization"]](self.mat_c)
        if config['h'] > 0:
            self.feed_forward = torch.nn.Sequential(
                torch.nn.Linear((config["n"] - 1) * config["m"], config["h"], bias=True),
                torch.nn.Tanh(),
                torch.nn.Linear(config["h"], config["V"], bias=False),
            )
        else:
            self.feed_forward = None
    

        if config['direct']:
            self.direct_connection = torch.nn.Linear(
                (config["n"] - 1) * config["m"], config["V"], bias=True
            )
        else:
            self.direct_connection = None

    def forward(self, inp_seq):
        """ Forwards pass for NPLM model"""
        # Encode the input sequence
        y_hat = torch.matmul(inp_seq, self.mat_c)
        # Concatenate look up table feature representations of each word.
        # Should be (n-1)*m x 1
        y_hat = torch.flatten(y_hat, start_dim=1, end_dim=-1)

        # Create an output matrix so that we can disable direct and 
        batch_size = inp_seq.shape[0]
        y_new = torch.zeros(
            batch_size, self.config['V'],
            device=y_hat.device, dtype=y_hat.dtype
        )
        # Feed Forward part
        if self.feed_forward:
            y_new += self.feed_forward(y_hat)
        if self.direct_connection:
            y_new += self.direct_connection(y_hat)
        # Now apply softmax
        return y_new
