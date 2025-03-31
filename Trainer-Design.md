# Trainer Design

## Overview
The `Trainer` class is a comprehensive training pipeline implementation for deep learning models in PyTorch. It encapsulates the entire training workflow including model initialization, data loading, optimization, scheduling, validation, and checkpointing.

## Key Design Principles

### 1. **Modular Configuration**
- Uses TOML configuration files for all parameters
- Separates configuration for:
  - Model architecture (`config.model`)
  - Training parameters (`config.train`)
  - Dataset specifications (`config.datasets`)

### 2. **Complete Training Loop**
- Implements warmup + cosine annealing learning rate schedule
- Supports both training and validation phases
- Includes test set evaluation
- Tracks multiple metrics (loss, PSNR, SSIM)

### 3. **Reproducibility Features**
- Seed initialization
- Deterministic mode option
- Code snapshot saving
- Comprehensive logging

### 4. **Flexible Components**
- Customizable weight initialization
- Multiple loss function options
- Extensible optimizer choices
- Mixed precision training support

## Workflow

1. **Initialization Phase**
   - Configuration loading
   - Directory setup
   - Model and optimizer initialization
   - Loss function selection
   - Learning rate scheduler setup

2. **Training Phase**
   - Warmup period (linear LR increase)
   - Main training (cosine LR decay)
   - Batch-wise mixed precision training
   - Periodic logging

3. **Evaluation Phase**
   - Validation set evaluation
   - Test set evaluation
   - Best model tracking

4. **Checkpointing**
   - Periodic model saving
   - Best model preservation
   - Full state saving (model, optimizer, scheduler)

## Components

### Model Initialization
- Uses `defaultnet` factory pattern
- Custom weight initialization options:
  - Normal, Xavier, Kaiming, Orthogonal, etc.
  - Separate BN layer initialization

### Data Handling
- Separate dataloaders for train/val/test
- Automatic device placement
- Input/output dimension matching

### Optimization
- Adam optimizer
- Sequential LR scheduler:
  - Linear warmup
  - Cosine annealing decay
- Gradient scaling for mixed precision

### Metrics
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity)
- Custom loss functions (L1, MSE)


## Usage Example

```python
# Basic usage
trainer = Trainer("my_config", torch.device("cuda"))
trainer.run_loop()

# Resume training
checkpoint = torch.load("path/to/checkpoint.pth")
trainer.model.load_state_dict(checkpoint["model_state_dict"])
trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
trainer.run_loop()  # Will continue from saved epoch
```

This design provides a solid foundation for training deep learning models with good practices for reproducibility and flexibility while leaving room for extensions like distributed training and advanced monitoring.
