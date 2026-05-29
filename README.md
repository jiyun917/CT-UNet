# CT-UNet

Collection of seismic-data interpolation models, organized by approach.

## Models

| Folder | Method | Entry point |
|---|---|---|
| `ct-unet/` | Curvelet-Transform U-Net | `CT_UNET.py` |
| `wt-unet/` | Wavelet-Transform U-Net | `WT_UNET.py` |
| `cddip/` | Curvelet-Domain Deep Image Prior | `CDDIP.py` |
| `fx-interp/` | f-x domain prediction-filter interpolation | `fx_interpolation.py` |

`udct.py` (Uniform Discrete Curvelet Transform) is bundled into the folders that import it (`ct-unet/`, `wt-unet/`).

## Usage

Each model is self-contained. From the model folder:

```bash
cd ct-unet  &&  python CT_UNET.py
cd wt-unet  &&  python WT_UNET.py
cd cddip    &&  python CDDIP.py
cd fx-interp && python fx_interpolation.py
```
