# ECG Point Detection - Lead I Only

Deep learning model for detecting P, Q, R, S, T points in single-lead (Lead I) ECG signals using Enhanced Residual SE U-Net architecture with dense skip connections and attention mechanisms.

## 📁 Project Structure

```
ecg_point_detection/
├── code/                          # Core implementation
│   ├── model.py                   # Enhanced model architecture (~27.9M params)
│   ├── model_arch.py              # Baseline model architecture (~12.4M params)
│   ├── dataset.py                 # HDF5-backed PyTorch dataset loader
│   ├── train.py                   # Training script with early stopping
│   ├── 01_build_ludb_index.py     # Step 1: Build index from preprocessed data
│   ├── 02_make_scaler_and_h5.py   # Step 2: Create HDF5 dataset with beat windows
│   └── test_batch.py              # Batch testing utilities
├── data/                          # Data files
│   ├── dataset.h5                 # HDF5 dataset (1812 beat windows)
│   ├── scaler.pkl                 # Global z-score normalization parameters
│   ├── ludb_index.csv             # Index of processed LUDB records
│   └── sample.*                   # Sample files for testing predict_custom.py
├── output/                        # Results and checkpoints
│   ├── model/
│   │   ├── baseline/best.pt       # Baseline model checkpoint
│   │   ├── enhanced/best.pt       # Enhanced model checkpoint
│   │   └── */eval_one.py          # Single sample evaluation scripts
│   └── results/                   # Evaluation results
│       ├── eval_baseline/         # Baseline model evaluation
│       └── eval_enhanced/         # Enhanced model evaluation
├── hpg/                           # HiPerGator/HPG scripts
│   ├── eval.py                    # Batch evaluation script
│   ├── eval_baseline.sh           # Baseline evaluation script
│   └── eval_enhanced.sh           # Enhanced evaluation script
├── evaluate_models.py             # Unified evaluation script (full/random)
├── predict_custom.py              # Custom prediction script for arbitrary ECG files
├── random_eval.py                 # Single random sample evaluation with visualization
└── requirements.txt               # Python dependencies
```

## 🎯 Model Architecture Overview

### Baseline Model (12.4M parameters)
- **Architecture**: Residual SE U-Net with Squeeze-and-Excitation blocks
- **Components**: Encoder-decoder with skip connections, SE attention
- **Heads**: Dual heads for heatmaps + position/existence prediction
- **Activation**: SiLU (Swish), GroupNorm, BCEWithLogitsLoss

### Enhanced Model (27.9M parameters)
- **Architecture**: Enhanced Residual SE U-Net with Dense Skip Connections + CBAM Attention
- **Key Improvements**:
  - **Dense Connections**: DenseNet-style feature reuse at each scale
  - **CBAM Attention**: Convolutional Block Attention Module (channel + spatial)
  - **Multi-scale Fusion**: Aggregated features across all encoder scales
  - **Optional Transformer**: Multi-head self-attention in bottleneck
  - **Deeper Network**: 2 residual blocks per scale vs 1 in baseline
- **Components**: CBAM attention, dense skip connections, multi-scale feature aggregation
- **Activation**: SiLU, GroupNorm, combined loss (heatmap + existence + position + order)

## 📊 Data Processing Pipeline

### Step 1: Data Preparation (`01_build_ludb_index.py`)
- **Input**: Preprocessed LUDB data (`processed_I_II/` directory)
- **Processing**:
  - Load existing `meta.csv` from preprocessing pipeline
  - Validate NPZ files contain Lead I data
  - Extract fiducial points (P, Q, R, S, T) for Lead I
  - Filter records with available annotations
- **Output**: `data/ludb_index.csv` with valid records

### Step 2: Dataset Creation (`02_make_scaler_and_h5.py`)
- **Input**: LUDB index + preprocessed NPZ files
- **Beat Window Extraction**:
  - **Window Size**: 1.2 seconds (600 samples @ 500Hz)
  - **Window Bounds**: -0.3s to +0.9s around each R-peak
  - **R-peak Position**: Fixed at sample 150 in each window
- **Preprocessing**:
  - Signals already bandpass filtered (0.5-40Hz) and z-score normalized per record
  - Extract Lead I signals from multi-lead recordings
  - Apply global z-score normalization across all windows
- **Label Generation**:
  - **Point Order**: P(0), Q(1), R(2), S(3), T(4)
  - **Point Indices**: Sample positions within window (-1 if missing)
  - **Existence**: Binary mask (0/1) for each point
  - **Heatmaps**: Gaussian distributions (σ=5 samples) centered on each point
- **Data Splitting**:
  - **By Record**: Avoid data leakage (80% train, 5% val, 15% test)
  - **Balance**: Max 100 windows per record, stratified by heart rate bins
  - **Heart Rate Bins**: Low(<60), Medium(60-90), High(>90) BPM
- **Output**: `data/dataset.h5` (compressed HDF5 with all splits)

### Data Statistics
- **Total Records**: 200 LUDB records processed
- **Valid Records**: Records with Lead I and fiducial annotations
- **Beat Windows**: 1,812 windows extracted
- **Split Distribution**:
  - Train: 1,437 windows (80% by record)
  - Validation: 88 windows (5% by record)
  - Test: 287 windows (15% by record)
- **Point Prevalence**:
  - P-wave: 76.7% present
  - Q-wave: 100% present
  - R-peak: 100% present (always at window center)
  - S-wave: 100% present
  - T-wave: 31.5% present

## 🔧 Model Training

### Training Configuration
- **Input**: Single channel (Lead I), 600 samples (1.2s window)
- **Output**: 3 prediction heads
  - Heatmaps: (5, 600) logit maps for each point type
  - Positions: (5,) normalized positions [0,1]
  - Existence: (5,) existence probabilities (logits)

### Loss Function (Combined)
```python
L_total = w_heat * L_heatmap + w_exist * L_existence + w_pos * L_position + w_order * L_order

# L_heatmap: BCE loss between predicted and ground truth heatmaps
# L_existence: BCE loss for point existence prediction
# L_position: SmoothL1 loss for position prediction (masked by existence)
# L_order: Penalty for violating P<Q<R<S<T order constraint
```

### Training Hyperparameters
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Scheduler**: Cosine annealing with 5-epoch warmup
- **Batch Size**: 32 (GPU), 16 (CPU if needed)
- **Early Stopping**: Patience=20 epochs on validation MAE
- **Mixed Precision**: Automatic mixed precision (AMP) for faster training
- **Data Augmentation**: Amplitude scaling, noise, baseline wander, time warping

### Training Hardware
- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **CPU**: Possible but slow (~10-20 hours vs ~2-4 hours GPU)
- **Memory**: ~8GB GPU memory for batch_size=32

## 📈 Evaluation Methodology

### Metrics
- **MAE (Mean Absolute Error)**: Average error in milliseconds
- **Point-wise MAE**: Separate MAE for P, Q, R, S, T points
- **Existence Accuracy**: Binary classification accuracy for point presence
- **Tolerance-based Accuracy**: Percentage within clinical tolerances
  - R-peak: ±20ms tolerance
  - Q/S: ±30ms tolerance
  - P/T: ±50ms tolerance

### Evaluation Process
1. **Model Prediction**: Run inference on test set
2. **Post-processing**: Decode predictions using heatmap peaks + position blending
3. **Error Calculation**: Compare predictions vs ground truth annotations
4. **Clinical Assessment**: Evaluate against medical standards

### Prediction Decoding
```python
# Blend heatmap peak and position prediction
blend_ratio = 0.7  # 70% heatmap, 30% position
t_heat = argmax(heatmap[k])  # Peak from heatmap
t_pos = round(position[k] * (L-1))  # Position prediction
t_final = round(blend_ratio * t_heat + (1-blend_ratio) * t_pos)
```

## 🚀 Usage

### Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Evaluate existing models
python evaluate_models.py --model enhanced --random_sample

# Run single random sample evaluation
python random_eval.py --model enhanced

# Predict on custom ECG files
python predict_custom.py --hea_file path/to/file.hea --dat_file path/to/file.dat --model enhanced
```

### Training from Scratch
```bash
# 1. Build LUDB index (if needed)
cd code
python 01_build_ludb_index.py

# 2. Create HDF5 dataset
python 02_make_scaler_and_h5.py

# 3. Train model
python train.py --data_dir ../data --output_dir ../output
```

### HiPerGator Training
```bash
# Upload to HiPerGator
scp -r ecg_point_detection username@hpg.rc.ufl.edu:/blue/group/

# SSH and setup
ssh username@hpg.rc.ufl.edu
cd /blue/group/ecg_point_detection
sbatch train_hpg.sh  # Training script
sbatch hpg/eval_enhanced.sh  # Evaluation script
```

## 📊 Performance Results

### Enhanced Model (Test Set)
- **Overall MAE**: ~8-12ms (varies by point)
- **R-peak MAE**: <5ms (excellent for clinical use)
- **Q/S MAE**: <10ms (good detection accuracy)
- **P/T MAE**: <15ms (acceptable for challenging points)
- **Existence Accuracy**: >95%

### Clinical Assessment
- **Excellent**: MAE < 10ms for R-peak
- **Good**: MAE < 20ms for Q/S, <30ms for P/T
- **Acceptable**: Within clinical tolerance ranges
- **Needs Improvement**: Exceeds clinical thresholds

## 🔍 Detailed Point Detection Process

### 1. Signal Preprocessing
- **Bandpass Filtering**: 0.5-40Hz (removes baseline drift and high-frequency noise)
- **Normalization**: Z-score normalization (mean=0, std=1) per record
- **Lead Selection**: Extract Lead I from multi-lead recordings

### 2. Beat Window Extraction
- **R-peak Detection**: Use expert annotations as reference points
- **Window Centering**: R-peak at sample 150 (300ms into 1.2s window)
- **Window Bounds**: ±300ms around R-peak for complete beat morphology

### 3. Model Inference
- **Input**: 1×600 normalized signal window
- **Multi-head Prediction**:
  - **Heatmap Head**: Probability distribution for each point type
  - **Position Head**: Direct regression of normalized positions
  - **Existence Head**: Binary classification for point presence
- **Post-processing**: Combine heatmap peaks and position predictions

### 4. Point Localization
```python
# For each point type (P, Q, R, S, T):
if existence_probability > threshold:
    # Find heatmap peak
    heatmap_peak = argmax(heatmap)
    
    # Get position prediction
    position_pred = sigmoid(position_logit) * (window_length - 1)
    
    # Blend predictions (70% heatmap, 30% position)
    final_position = round(0.7 * heatmap_peak + 0.3 * position_pred)
    
    # Convert to absolute time (milliseconds)
    time_ms = (final_position / fs) * 1000
```

### 5. Error Analysis
- **Temporal Accuracy**: Compare predicted vs ground truth positions
- **Clinical Relevance**: Assess against medical tolerance thresholds
- **Point-specific Challenges**:
  - **P-wave**: Often low amplitude, variable morphology
  - **T-wave**: Can be inverted or biphasic, sometimes absent
  - **Q/S waves**: Sharp, high-frequency features
  - **R-peak**: Most prominent, easiest to detect

## 🔧 Technical Implementation Details

### Model Architecture Details

#### Encoder (Downsampling Path)
- **Input Projection**: 1×600 → 32×600 (7×1 conv, GroupNorm, SiLU, CBAM)
- **Encoder Blocks**: 4 scales (32→64→128→256→512 channels)
- **Dense Connections**: Feature concatenation at each scale
- **Attention**: CBAM (channel + spatial) at each residual block
- **Downsampling**: Strided convolution with attention

#### Bottleneck
- **Depth**: 512 channels, 2 residual blocks
- **Transformer Option**: Multi-head self-attention (8 heads)
- **Global Context**: Attend across entire 1.2s window

#### Decoder (Upsampling Path)
- **Upsampling**: Linear interpolation + 1×1 conv
- **Skip Connections**: Dense concatenation from encoder features
- **Feature Fusion**: CBAM-attended concatenation
- **Multi-scale Aggregation**: Pool features from all scales

#### Prediction Heads
- **Head A (Global)**: Multi-scale features → positions + existence
  - Input: 64×5 features (one per scale + bottleneck)
  - Architecture: MLP (512→256→128→10)
  - Output: 5 positions + 5 existence logits
- **Head B (Local)**: Decoder features → heatmaps
  - Input: 32×600 features
  - Architecture: Conv(64) → CBAM → Conv(5)
  - Output: 5×600 heatmap logits

### Loss Function Details
```python
# Heatmap Loss (BCE)
L_heat = BCE(heatmap_pred_logits, heatmap_true)

# Existence Loss (BCE)
L_exist = BCE(existence_logits, existence_true)

# Position Loss (SmoothL1, masked)
valid_points = existence_true > 0.5
L_pos = SmoothL1(positions_pred[valid_points], positions_true[valid_points])

# Order Loss (penalty for P≥Q, Q≥R, R≥S, S≥T)
L_order = sum(max(0, pred_i - pred_{i+1} + margin)^2 for i in range(4))
```

### Data Augmentation
- **Amplitude Scaling**: ±15% random scaling
- **Gaussian Noise**: 0.01-0.05 std random noise
- **Baseline Wander**: Low-frequency sine waves (0.1-0.5Hz)
- **Time Warping**: ±5% random temporal stretching
- **Polarity Flip**: Random signal inversion (rare, 10%)

## 📚 Dependencies

```
torch>=1.9.0          # PyTorch with CUDA support
torchvision>=0.10.0
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
h5py>=3.1.0
tqdm>=4.62.0
wfdb>=4.0.0
```

## 🎯 Key Innovations

1. **Dual Prediction Heads**: Combine global regression with local heatmap detection
2. **Dense Skip Connections**: Reuse features across encoder scales (DenseNet-style)
3. **CBAM Attention**: Joint channel and spatial attention for better feature selection
4. **Multi-scale Feature Aggregation**: Fuse information from all network scales
5. **Order-aware Loss**: Explicit constraint to maintain physiological point ordering
6. **Clinical Evaluation**: Metrics designed for medical acceptability thresholds

## 🔬 Research Context

This implementation is based on the Lobachevsky University Electrocardiography Database (LUDB):

**Citation**:
```
Kalyakulina AI, et al. (2020). LUDB: A New Open-Access Validation Tool
for Electrocardiogram Delineation Algorithms. IEEE Access, 8:186181-186190.
```

**Key Challenges Addressed**:
- Single-lead ECG analysis (Lead I only)
- Variable point presence (P and T waves often absent)
- Clinical accuracy requirements (milliseconds precision)
- Robustness to noise and morphological variations
- Real-time processing capability

## 🚦 Troubleshooting

### Common Issues

**Memory Errors**:
```bash
# Reduce batch size
python train.py --batch_size 16
```

**Slow Training**:
- Enable mixed precision (default)
- Use GPU if available
- Reduce model depth if needed

**Poor Convergence**:
- Check learning rate (1e-3 default)
- Verify data preprocessing
- Enable gradient clipping

**Import Errors**:
- Ensure all files are in `code/` directory
- Check Python path includes project root

### Performance Optimization

**For Better Accuracy**:
- Increase model depth (more residual blocks)
- Enable transformer bottleneck
- Use larger windows (1.5s instead of 1.2s)
- Add more data augmentation

**For Faster Inference**:
- Reduce model parameters
- Use smaller kernel sizes
- Disable transformer components
- Quantize model weights

## 📄 License

This project is for research and educational purposes. Please cite appropriately if used in academic work.

---

*Built with PyTorch • Trained on LUDB • Designed for Clinical ECG Analysis*