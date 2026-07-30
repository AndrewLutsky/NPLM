import yaml
from NPLM import NPLM
from nltk.corpus import brown


def load_config(file_path="config.yaml"):
    """Safely loads a YAML configuration file."""
    try:
        with open(file_path, "r") as stream:
            # safe_load prevents arbitrary code execution
            return yaml.safe_load(stream)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return None

def main():
    config = load_config()
    model_config = config['model']
    model = NPLM(model_config)
    corpus = brown.words()
    set_words = set(corpus)

    num_words = model['n']


    
    


if __name__ == "__main__":
    main()
