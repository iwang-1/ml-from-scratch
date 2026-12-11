# ml-from-scratch

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Machine learning models written with NumPy and PyTorch.

**`models/`** (plain NumPy, no scikit-learn)
- `decision_tree.py`: binary decision tree trained with minimum classification error
- `knn.py`: k-nearest-neighbors classifier
- `gradient_descent.py`: gradient descent with a 1/sqrt(t) step size
- `pca.py`: PCA via eigendecomposition of the covariance matrix

**`notebooks/`**
- `two-layer-network-from-scratch`: forward and backward propagation by hand, applied to cat vs non-cat images and IMDB sentiment
- `bird-classifier-pytorch`: bird vs non-bird image classifier in PyTorch
- `semantic-segmentation`: segmentation model trained on an animal image dataset

Data files are not included, so the notebooks will not run as-is.
