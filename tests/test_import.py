"""Minimal import check for the released model modules."""

from model.autoencoder import build_model
from model.gat import GAT
from model.loss_func import sce_loss


def main():
    assert callable(build_model)
    assert GAT is not None
    assert callable(sce_loss)
    print("CAGE core modules imported successfully.")


if __name__ == "__main__":
    main()

