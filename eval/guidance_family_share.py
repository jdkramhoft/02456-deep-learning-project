# this script is used to evaluate the share of generated proteins that are classified into a target family (e.g., HU) by a pre-trained classifier, across different guidance strengths.
#  It reads the generated sequences from CSV files, classifies them using the specified model, and outputs the results to a new CSV file.
import argparse
import glob
import os

import pandas as pd
import torch

from protgen.data.make_data import FAMILIES, MAX_DATA_LENGTH, VOCABULARY
from protgen.models.classifier import Transformer_Classifier

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


@torch.no_grad()
def classify(model, sequences, batch_size=64):
    #(family probabilities, valid mask) for each sequence. Invalid sequences get NaN.
    probabilities = torch.full((len(sequences), len(FAMILIES)), float("nan"))
    valid = [bool(s) and set(s) <= AMINO_ACIDS and len(s) <= MAX_DATA_LENGTH - 2 for s in sequences]
    todo = [i for i, ok in enumerate(valid) if ok]
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        longest = max(len(sequences[i]) for i in chunk) + 1
        tokens = torch.full((len(chunk), longest), VOCABULARY["<PAD>"], dtype=torch.long)
        for row, i in enumerate(chunk):
            ids = [VOCABULARY["<BOS>"]] + [VOCABULARY[a] for a in sequences[i]]
            tokens[row, :len(ids)] = torch.tensor(ids)
        logits = model(tokens)  # BATCH x LENGTH x NUMBER_OF_FAMILIES; the model is causal, so padding after a protein does not matter
        for row, i in enumerate(chunk):
            probabilities[i] = logits[row, len(sequences[i])].softmax(dim=-1)  # index L: BOS and L residues have been read
    return probabilities, torch.tensor(valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="results/sequences/guidance_*_gen_seq_HU_with_classifier.csv")
    parser.add_argument("--classifier", default="classifier_weights.pt")
    parser.add_argument("--target", default="HU")
    parser.add_argument("--out", default="results/classifier_guidance_family_share.csv")
    args = parser.parse_args()

    model = Transformer_Classifier()
    model.load_state_dict(torch.load(args.classifier, map_location="cpu", weights_only=True))
    model.eval()
    target = FAMILIES.index(args.target)

    rows = []
    for path in glob.glob(args.samples):
        name = os.path.basename(path)
        strength = float(name.split("_")[1])
        sequences = pd.read_csv(path)["sequence"].fillna("").tolist()
        probabilities, valid = classify(model, sequences)
        predicted = probabilities[valid].argmax(dim=-1)
        rows.append({"lambda": strength, "n": len(sequences), "n_valid": int(valid.sum()),
                     "share_HU": float((predicted == target).float().mean()),
                     "mean_p_HU": float(probabilities[valid][:, target].mean())})
    table = pd.DataFrame(rows).sort_values("lambda")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.round(3).to_string(index=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
