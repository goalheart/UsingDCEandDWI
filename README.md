# UsingDCEandDWI

**DMFNet** is a dual-stream 3D neural network for lesion segmentation from paired dynamic contrast-enhanced (DCE) and diffusion-weighted imaging (DWI) MRI volumes. It combines modality-specific feature extraction, bidirectional cross-modal fusion, and spatially adaptive local and recurrent context modeling.

## Architecture

```mermaid
flowchart TD
    DCE[DCE volume] --> S0[DCE stem]
    DWI[DWI volume] --> S1[DWI stem]
    S0 --> E0[DCE encoder]
    S1 --> E1[DWI encoder]
    E0 --> F[Bidirectional local fusion]
    E1 --> F
    F --> C1[Shared stage 1 · 128 channels]
    C1 --> C2[Local / RWKV stage · 256 channels]
    C2 --> C3[Shared stage 3 · 384 channels]
    C3 --> C4[Bottleneck · 512 channels]
    C4 --> D[Multiscale decoder]
    C3 -. skip .-> D
    C2 -. skip .-> D
    C1 -. skip .-> D
    S0 -. stem skip .-> D
    S1 -. stem skip .-> D
    DCE --> FS[Full-resolution joint stem]
    DWI --> FS
    FS -. skip .-> D
    D --> Y[Full-resolution segmentation logits]
```

- **Modality-specific encoding.** Separate convolutional stems and depthwise-separable encoders preserve DCE and DWI features. The early convolution kernels and strides adapt to the input voxel spacing.
- **Bidirectional local fusion.** A regional utility estimator and learnable channel coefficients modulate the paired features. Shared low-rank query, key, and value projections support cross-modal reads in both directions over a 1 × 3 × 3 neighborhood. A learnable rejection threshold controls the contribution of local residuals. The fusion layer also supports a sample-conditioned channel offset.
- **Dynamic local–RWKV context.** A depthwise convolutional path extracts local features, while a recurrent weighted key-value operator scans along the depth, height, and width axes in both directions. A spatial router uses instance normalization, pointwise convolutions and softmax to combine the two paths at each voxel.
- **Shared encoder and decoder.** The fused features pass through a shared multiscale encoder. The decoder combines encoder skips with high-resolution stem features and produces two-channel segmentation logits at the original spatial resolution.

All modules are implemented in [`model.py`](model.py) using PyTorch.

## Usage

Install PyTorch according to the [official installation guide](https://pytorch.org/get-started/locally/), then run the following example.

```python
import torch
from model import DMFNet

model = DMFNet(spacing=(4.0, 1.5, 1.5))
model.eval()

# Synthetic paired input: batch, modality (DCE, DWI), depth, height, width.
x = torch.randn(1, 2, 16, 32, 32)
with torch.inference_mode():
    logits = model(x)
    mask = logits.argmax(dim=1)

print(logits.shape)  # torch.Size([1, 2, 16, 32, 32])
print(mask.shape)    # torch.Size([1, 16, 32, 32])
```

The spacing tuple follows `(D, H, W)` in millimeters. Use spatial dimensions large enough for the encoder's downsampling hierarchy and provide DCE and DWI in a common voxel grid. The model returns raw background and lesion logits.

### Model interface

| Option | Description |
| --- | --- |
| `spacing` | Voxel spacing in depth, height and width order. |
| `deep_supervision` | Return the full-resolution logits followed by four lower-resolution outputs. |
| `conditional_offset` | Enable sample-conditioned channel offsets in the fusion module. |
| `return_auxiliary` | Forward-call option that also returns modality-specific auxiliary logits and the regional utility map. |

The regional utility contribution is controlled by `model.fusion.gate.set_gate_strength(strength)`. Its initialization is zero and a value of `1.0` enables the full bounded utility correction.
