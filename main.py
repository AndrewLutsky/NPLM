"""
Main file for training and logging model metrics.
"""

import yaml
import torch
from tqdm import tqdm
import mlflow
import numpy as np
from datasets import BrownOHEDataset
from nplm import NPLM
from custom_logging import log_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_config(file_path="config.yaml"):
    """Safely loads a YAML configuration file."""
    try:
        with open(file_path, "r", encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return None


def test_model(model,
               test_loader,
               loss_function,
               ):
    """Fxn for testing model"""
    model.eval()
    rolling_loss = 0.0
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            data = data.to(device)
            output = model(
                data[:,:-1,]
            )
            loss = loss_function(
                output,
                data[:,-1,],
            )
            rolling_loss += (loss.item() - rolling_loss) / (i + 1)
            mlflow.log_metric("Testing Loss", rolling_loss, step=i)
            mlflow.log_metric("Testing Perplexity", np.exp(rolling_loss), step=i)

def main():
    """
    Main function/script for training custom NPLM
    """
    # Set experiment.
    mlflow.set_experiment("Neural Probabilistic Language Models")
    mlflow.config.enable_system_metrics_logging()
    mlflow.config.set_system_metrics_sampling_interval(1)
    config = load_config()

    dataset = BrownOHEDataset(config["seq_len"])
    model_config = config["model"]
    model_config["V"] = len(dataset.get_words())
    model = NPLM(model_config).to(device)
    
    corpus = list(brown.words())

    train_corpus = corpus[:800_000]
    val_corpus = corpus[800_000:1_000_000]
    test_corpus = corpus[1_000_000:]
    train_dataset = NltkOHEDataset(
        corpus=train_corpus,
        seq_len=config["seq_len"],
        min_freq=config.get("min_freq", 3),
    )

    val_dataset = NltkOHEDataset(
        corpus=val_corpus,
        seq_len=config["seq_len"],
        min_freq=config.get("min_freq", 3),
    )
    test_dataset = NltkOHEDataset(
        corpus=test_corpus,
        seq_len=config["seq_len"],
        min_freq=config.get("min_freq", 3),
    )


    mlflow.log_params(model_config)
    print("loaded and initialized model!")

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config['batch_size']
    )
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=config['batch_size'])
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config['batch_size'])

    loss_function = torch.nn.CrossEntropyLoss()
    others = [p for name, p in model.named_parameters() if "bias" not in name]
    bias_params = [p for name, p in model.named_parameters() if "bias" in name]
    optimizer = torch.optim.SGD(
        [
            {"params": others, "weight_decay": 1e-4},
            {"params": bias_params, "weight_decay": 0},
        ],
        lr=1e-3,
    )
    lr_decay = 1e-8
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda t: 1.0 / (1.0 + lr_decay * t)
    )

    for epoch in range(20):
        for i, data in enumerate(tqdm(train_loader)):
            data = data.to(device)
            optimizer.zero_grad()
            output = model(
                data[:,:-1,]
            )
            loss = loss_function(
                output,
                data[:,-1,],
            )
            step = epoch * len(train_loader) + i
            if i % 10000 == 0:
                mlflow.log_metric("Training Loss", loss.item(), step=step)
                mlflow.log_metric("Training Perplexity", np.exp(loss.item()), step=step)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if i % 10000 == 0:
                mlflow.log_metric("Learning Rate", optimizer.param_groups[0]["lr"], step=step)

                if model.feed_forward is not None:
                    log_matrix(list(model.feed_forward.parameters())[0], artifact_file="mat_linear.png", step=i)
                elif model.direct_connection is not None:
                    log_matrix(list(model.direct_connection.parameters())[0], artifact_file="mat_linear.png", step=i)

            # Run validation batch
            with torch.no_grad():
                if (i % 10000 == 0):
                    data = next(iter(val_loader))
                    data = data.to(device)
                    optimizer.zero_grad()
                    val_output = model(
                        data[:,:-1,]
                    )

                    loss = loss_function(
                        val_output,
                        data[:,-1,],
                    )
                    step = epoch * len(train_loader) + i
                    mlflow.log_metric("Validation Loss", loss.item(), step=step)
                    mlflow.log_metric(
                        "Validation Perplexity", np.exp(loss.item()), step=step
                    )
                    optimizer.zero_grad()
        mlflow.pytorch.log_model(pytorch_model = model, artifact_path=f"nplm_batch_1_epoch_{epoch}", serialization_format="pickle")
    test_model(model, test_loader, loss_function)


if __name__ == "__main__":
    main()
