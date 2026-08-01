"""
Main file for training and logging model metrics.
"""

import yaml
import torch
from tqdm import tqdm
import mlflow
from datasets import BrownOHEDataset
from NPLM import NPLM
def load_config(file_path="config.yaml"):
    """Safely loads a YAML configuration file."""
    try:
        with open(file_path, "r", encoding='utf-8') as stream:
            return yaml.safe_load(stream)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return None


def main():
    """
    Main function/script for training custom NPLM
    """
    # Set experiment.
    mlflow.set_experiment("Neural Probabilistic Language Models")
    mlflow.config.enable_system_metrics_logging()
    mlflow.config.set_system_metrics_sampling_interval(1)
    config = load_config()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = BrownOHEDataset(config['seq_len'])
    model_config = config["model"]
    model_config['V'] = len(dataset.get_words())
    model = NPLM(model_config).to(device)
    num_words = model_config["n"]

    
    mlflow.log_params(model_config)
    train_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.99, 0.01] # change back to train_size and test_size
    )
    print("loaded and initialized model!")

    train_loader, test_loader =  torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True), torch.utils.data.DataLoader(test_dataset, batch_size = 32, shuffle=True)
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 1e-1)

    for epoch in range(10):
        for i, data in enumerate(tqdm(train_loader)):
            data = data.to(device)
            optimizer.zero_grad()
            output = model(data[:, :-1,])
            loss = loss_function(output, data[:,-1,])
            mlflow.log_metric("loss", loss.item(), step=epoch *len(train_loader) + i)
            loss.backward()
            optimizer.step()

if __name__ == "__main__":
    main()
