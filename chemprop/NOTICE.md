# chemprop (bundled source)

This folder is the source of [Chemprop](https://github.com/chemprop/chemprop) version 2.0.5 (MIT License, see
LICENSE.txt), included so that the rejection model can be trained and used without installing chemprop.

Local modification: `models/model.py` additionally logs the validation loss with the training loss weights
(`val_loss_weighted`, used for checkpoint selection by `rejection_model/mpnn.py`). The rest is unchanged.

Heid, E. et al. Chemprop: a machine learning package for chemical property prediction. *J. Chem. Inf. Model.* 64,
9–17 (2024).
