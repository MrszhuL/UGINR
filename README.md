# Unstructured Data Compression with SIREN Networks

Neural implicit representation-based compression for 3D unstructured data using SIREN (Sinusoidal Representation Networks). Inspired by [Neurcomp](https://github.com/matthewberger/neurcomp).

## Overview

This project compresses unstructured girds (e.g., CFD simulation data) by encoding them as compact neural network parameters. The approach uses value-based K-Means clustering to partition the data, training separate SIREN networks for each region, and applying weight quantization for further compression.

## Features

- **Implicit neural representation** using SIREN architecture
- **K-Means clustering** for adaptive spatial partitioning
- **Weight quantization** for compact storage
- **Configurable compression ratios** (default: 60x)
- **VTK format support** for unstructured grid data


## How It Works

1. **Clustering**: K-Means partitions data by scalar values (default: 75 clusters)
2. **Training**: Each cluster trains a dedicated SIREN network
3. **Quantization**: Network weights are quantized using K-Means
4. **Encoding**: Quantized weights are bit-packed into binary format
5. **Reconstruction**: Networks reconstruct field values at query points

## Outputs

- `.pth` - PyTorch model weights
- `.json` - Training configuration and metrics (PSNR, MSE, RMSE)
- `.compressed` - Binary compressed representation
- `.vtk` - Reconstructed VTK unstructured grid

## Citation

This work builds upon SIREN and Neurcomp:

```bibtex
@inproceedings{sitzmann2020implicit,
  title={Implicit neural representations with periodic activation functions},
  author={Sitzmann, Vincent and Martel, Julien and Bergman, Alexander and Lindell, David and Wetzstein, Gordon},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}

@article{lu2021compressive,
  title={Compressive neural representations of volumetric scalar fields},
  author={Lu, Yuzhe and Jiang, Kairong and Levine, Joshua A and Berger, Matthew},
  journal={Computer Graphics Forum},
  volume={40},
  number={3},
  pages={135--146},
  year={2021}
}
```
