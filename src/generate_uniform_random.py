import random

import torch.nn.functional as F
import torch
from torch import nn
import pandas as pd

from protgen.data.make_data import AMINO_ACIDS, MAX_DATA_LENGTH, VOCABULARY, VOCABULARY_SIZE
from protgen.models.mlp import CONTEXT_SIZE, MultiLayerPerceptron
from protgen.models.transformer import Transformer
from protgen.models.classifier import Transformer_Classifier

def main():
    options = list(AMINO_ACIDS) + ["<EOS>"]
    
    for _ in range(256):
        
        selection = ""
        protein = ""

        while(len(protein) < 127):
            selection = random.choice(options)
            if selection == "<EOS>":
                break
            protein += selection

        print(protein)

if __name__ == "__main__":
    main()