# DataLoader and Dataset Design

## Overview

This implementation provides a flexible data loading pipeline for image processing tasks, particularly suited for image degradation/restoration tasks like super-resolution, demosaicing, and inpainting.

## Key Components

### DefaultDataset Class

The core dataset class that handles:
- Image loading and preprocessing
- Data augmentation
- Path management

#### Design Features

1. **Flexible Configuration**:
   - Uses a configuration object (`Config`) to control all parameters
   - Supports different modes (train/val/test) with different behaviors

2. **Augmentation Pipeline**:
   - Uses `Albumentations` for efficient image augmentations
   - Only applies augmentations during training
   - Includes rotation, flips, color jitter, and random cropping

3. **Parallel Processing**:
   - Uses ThreadPoolExecutor for parallel pipeline execution
   - Supports multiple degradation pipelines

4. **Type Safety**:
   - Extensive use of type hints
   - Clear input/output contracts

### get_dataloader Function

A factory function that creates appropriate DataLoader instances based on the mode.

#### Design Features

1. **Mode-Specific Configuration**:
   - Different behaviors for train/val/test modes
   - Adjusts batch size and shuffling automatically

2. **Parallel Loading**:
   - Configurable number of workers
   - Uses 'spawn' context for safer multiprocessing

3. **Memory Optimization**:
   - Pin memory option for faster GPU transfers
   - Custom collate function for efficient batching

## Pipeline Architecture

```
Image Loading → Augmentation → Degradation Pipeline → Batch Preparation
                     ↑
               (Training only)
```

## Degradation Pipelines

Three main degradation approaches are implemented:

1. **Bayer Demosaicing** (`mosaic_CFA_Bayer_pipeline`)
2. **Super-Resolution** (`sisr_pipeline`)
3. **Inpainting** (`inpaint_pipeline`)

During training, one is randomly selected for each batch.


## Usage Example

```python
config = Config(...)
train_loader = get_dataloader(config, "train", device)
for batch in train_loader:
    # batch contains H_img, L_img, R_img, mask, etc.
    train_model(batch)
```

This design provides a good balance between flexibility and performance, while maintaining clean code organization. The use of partial functions for the collate_fn and the config-driven approach make it easy to modify behavior without changing core implementations.
