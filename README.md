# FPC-Net

This repository contains the public training and evaluation entry points for a remote-sensing change detection model.

## Privacy-Safe Defaults

The public scripts use placeholder paths and neutral run names by default. Replace them with your own local paths when running experiments:

```bash
python train.py --dataset_root /path/to/change_detection_dataset --run_id public_experiment
python predict_every.py --dataset_root /path/to/change_detection_dataset --run_id public_eval
```

Generated outputs are written under `checkpoints/` and `vis/`. Local datasets, checkpoints, logs, and model weights are ignored by Git.

## Expected Dataset Interface

The training code expects each batch to provide:

- `A`: image at time 1
- `B`: image at time 2
- `L`: change label
- `aux1`: auxiliary label at time 1
- `aux2`: auxiliary label at time 2

If your data loader uses different key names, update the key mapping in `trainer.py`.
