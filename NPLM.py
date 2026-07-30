"""
Author: Andrew Lutsky
Date: Jul 30, 2026
"""
import torch
import torch.nn as nn
import yaml

init_dict = {"kaiming_uniform_": torch.nn.init.kaiming_uniform_}

class NPLM(nn.Module):
    """ NPLM class """
    def __init__(self, config):
        super().__init__()
        # Add one for unkown words.
        inp_Mat_C = torch.empty(config['V'] + 1, config['m'])
        mat_C = init_dict[config['initialization']](inp_Mat_C)
        feed_forward = torch.nn.Sequential(
                                                torch.nn.Linear(config['h'], (config['n'] - 1) * config['m'], bias = True),
                                                torch.nn.Tanh()
                                           )

        direct_connection = torch.nn.Linear(config['V'], (config['n'] - 1) * config['m'], bias=True)

        


    def forward(self, inp_seq):
        # Encode the input sequence
        y_hat = torch.matmul(mat_C, inp_seq)


        # Concatenate look up table feature representations of each word.
        # Should be (n-1)*m x 1
        y_hat = torch.flatten(y_hat, start_dim = 0, end_dim = -1)

        # Feed Forward part
        y_new = feed_forward(y_hat) + direct_connection(y_hat)

        # Now apply softmax
        torch.nn.Softmax(y_new)







