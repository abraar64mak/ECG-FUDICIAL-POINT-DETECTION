#!/usr/bin/env python3
"""
Custom ECG File Prediction Script

Usage:
    python predict_custom.py --hea_file /path/to/file.hea --dat_file /path/to/file.dat [--ann_file /path/to/file.i] [--model baseline|enhanced|both]

Examples:
    python predict_custom.py --hea_file data/sample.hea --dat_file data/sample.dat
    python predict_custom.py --hea_file data/sample.hea --dat_file data/sample.dat --ann_file data/sample.i --model enhanced
    python predict_custom.py --hea_file data/sample.hea --dat_file data/sample.dat --model both
"""

import os
import sys
import argparse
import random
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch

# Add code directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

def load_ecg_data(hea_path, dat_path):
    """Load ECG data from WFDB files or simple formats."""
    try:
        import wfdb
        print(f"Loading ECG data from: {hea_path}")

        # Read the record
        record = wfdb.rdrecord(hea_path.replace('.hea', ''))
        signal = record.p_signal[:, 0] if record.p_signal.ndim > 1 else record.p_signal
        fs = record.fs

        print(f"✓ Loaded signal: {len(signal)} samples, {fs} Hz")
        return signal.astype(np.float32), fs

    except Exception as e:
        print(f"WFDB loading failed ({e}), trying simple format...")

        # Fallback: try to read simple binary format
        try:
            # Read header file to get basic info
            with open(hea_path, 'r') as f:
                header_line = f.readline().strip()
                parts = header_line.split()
                if len(parts) >= 3:
                    fs = int(parts[2])  # Assume format: name channels fs samples
                else:
                    fs = 500  # Default

            # Read binary data file (assume int16)
            signal_int16 = np.fromfile(dat_path, dtype=np.int16)
            signal = signal_int16.astype(np.float32) / 1000.0  # Convert back to mV

            print(f"✓ Loaded signal (simple format): {len(signal)} samples, {fs} Hz")
            return signal, fs

        except Exception as e2:
            print(f"✗ Error loading files: {e2}")
            print("Supported formats:")
            print("  - WFDB format (.hea + .dat) - requires: pip install wfdb")
            print("  - Simple binary format (.hea + .dat as int16)")
            sys.exit(1)

def load_annotations(ann_path):
    """Load ground truth annotations if available."""
    if not ann_path or not os.path.exists(ann_path):
        print("ℹ️  No annotations file provided or file not found")
        return None

    try:
        import wfdb
        print(f"Loading annotations from: {ann_path}")

        ann = wfdb.rdann(ann_path.replace('.i', ''), extension='i')

        # Convert to the format expected by the plotting function
        points_idx = np.full((5,), -1, dtype=np.int64)
        exist = np.zeros((5,), dtype=np.float32)

        if hasattr(ann, 'sample') and len(ann.sample) > 0:
            label_map = {'p': 0, 'P': 0, 'q': 1, 'Q': 1, 'r': 2, 'R': 2, 's': 3, 'S': 3, 't': 4, 'T': 4}

            if hasattr(ann, 'symbol'):
                used = [False] * 5
                for s, sym in zip(ann.sample, ann.symbol):
                    if sym in ann.symbol and sym in label_map:
                        k = label_map[sym]
                        if not used[k]:
                            points_idx[k] = int(s)
                            exist[k] = 1.0
                            used[k] = True
            else:
                # Assume first annotation is R-peak
                if len(ann.sample) > 0:
                    points_idx[2] = int(ann.sample[0])
                    exist[2] = 1.0

        print(f"✓ Loaded annotations: {np.sum(exist)} points found")
        return points_idx, exist

    except Exception as e:
        print(f"⚠️  Could not load annotations: {e}")
        return None

def load_model(model_type):
    """Load the specified model."""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if model_type == 'baseline':
            import importlib.util
            spec = importlib.util.spec_from_file_location("model_arch", "code/model_arch.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            model = mod.create_model(input_channels=1, num_points=5, use_transformer=False)
        else:  # enhanced
            from model import create_model
            model = create_model(input_channels=1, num_points=5, use_transformer=False)

        model_path = f"output/model/{model_type}/best.pt"
        if not os.path.exists(model_path):
            print(f"✗ Model file not found: {model_path}")
            return None

        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        print(f"✓ Loaded {model_type} model")
        return model, device

    except Exception as e:
        print(f"✗ Error loading {model_type} model: {e}")
        return None

def run_inference(model, window_norm, device):
    """Run inference on a normalized 1.2s window (length 600)."""
    try:
        # Convert to tensor and add batch/channel dimensions
        x = torch.from_numpy(window_norm).float().unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(x)

            # Decode predictions
            heatmaps = pred['heatmaps'][0].cpu()  # (5, L)
            positions = pred['positions'][0].cpu()  # (5,)
            existence = pred['existence'][0].cpu()  # (5,)

            # Apply sigmoid to get probabilities
            heat = torch.sigmoid(heatmaps)
            exist_prob = torch.sigmoid(existence)

            # Decode point locations
            L = heat.shape[-1]
            pred_idx = torch.full((5,), -1, dtype=torch.long)
            exist_bin = (exist_prob > 0.5).float()

            for k in range(5):
                if exist_bin[k] > 0:
                    # Use heatmap argmax blended with position prediction
                    t_heat = torch.argmax(heat[k]).item()
                    t_tau = int(round(positions[k].item() * (L - 1)))
                    t = int(round(0.7 * t_heat + 0.3 * t_tau))
                    t = max(0, min(t, L - 1))
                    pred_idx[k] = t

        return pred_idx.numpy(), exist_bin.numpy(), exist_prob.numpy()

    except Exception as e:
        print(f"✗ Error during inference: {e}")
        return None, None, None

def extract_beat_windows_like_training(signal, r_peaks, fs=500, window_duration=1.2, before_r=0.3, after_r=0.9):
    """Extract beat windows exactly like training: centered on R-peaks."""
    window_samples = int(window_duration * fs)  # 600 samples
    before_samples = int(before_r * fs)  # 150 samples
    after_samples = int(after_r * fs)   # 450 samples

    windows = []
    for r_idx in r_peaks:
        # Calculate window boundaries (R at before_samples position)
        start_idx = r_idx - before_samples
        end_idx = start_idx + window_samples

        # Check bounds
        if start_idx < 0 or end_idx >= len(signal):
            continue

        window_signal = signal[start_idx:end_idx]
        if len(window_signal) != window_samples:
            continue

        windows.append((window_signal, start_idx))

    return windows

def select_window(signal, fs, ann_tuple=None, mode='random', length=600):
    """Select a 1.2s window using training logic: center on R-peak."""
    L = len(signal)

    if ann_tuple is not None:
        true_idx, true_exist = ann_tuple
        r_peaks = []
        if true_exist[2] > 0.5 and true_idx[2] >= 0:  # R exists
            r_peaks = [true_idx[2]]

        # Try to extract windows like training
        windows = extract_beat_windows_like_training(signal, r_peaks, fs=fs)
        if windows:
            # Pick first (or random if mode=='random')
            if mode == 'random' and len(windows) > 1:
                win_signal, start = random.choice(windows)
            else:
                win_signal, start = windows[0]
            return win_signal, start

    # Fallback: random window if no R-peaks or extraction failed
    if L <= length:
        return signal[:length] if L >= length else np.pad(signal, (0, length-L)), 0

    start = random.randint(0, L - length)
    return signal[start:start+length], start

def shift_annotations_to_window(true_idx, true_exist, start, length, r_peak_in_window=None):
    """Shift full-record annotations into window coordinates, like training."""
    if true_idx is None or true_exist is None:
        return None, None

    shifted_idx = np.full((5,), -1, dtype=np.int64)
    shifted_exist = np.zeros((5,), dtype=np.float32)

    # In training, R is always at position 150 (before_samples)
    if r_peak_in_window is not None and true_exist[2] > 0.5:
        shifted_idx[2] = int(r_peak_in_window)  # R at before_samples (150)
        shifted_exist[2] = 1.0

    # Find other points relative to window start
    point_names = ['p', 'q', 's', 't']
    point_indices = [0, 1, 3, 4]  # P=0, Q=1, S=3, T=4

    for point_name, point_idx in zip(point_names, point_indices):
        if true_exist[point_idx] > 0.5 and true_idx[point_idx] >= 0:
            s = true_idx[point_idx]
            if start <= s < start + length:
                shifted_idx[point_idx] = int(s - start)
                shifted_exist[point_idx] = 1.0

    return shifted_idx, shifted_exist

def create_visualization(signal, fs, pred_idx, pred_exist, true_idx=None, true_exist=None, model_name="Model", output_path=None):
    """Create visualization of predictions."""
    try:
        L = len(signal)
        t = np.arange(L) / fs

        plt.figure(figsize=(15, 8))

        # Main ECG plot
        plt.subplot(2, 1, 1)
        plt.plot(t, signal, 'k-', lw=1.2, alpha=0.9)

        # If signal was padded, show only original length for plotting
        plot_length = min(L, 2500)  # Show max 5 seconds for readability

        colors = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00', '#984ea3']
        labels = ['P','Q','R','S','T']

        # Plot predictions (only if within signal bounds)
        for i, (c, lbl) in enumerate(zip(colors, labels)):
            if pred_exist is not None and i < len(pred_exist) and pred_exist[i] > 0.5 and pred_idx[i] >= 0 and pred_idx[i] < plot_length:
                x = pred_idx[i] / fs
                plt.scatter(x, signal[pred_idx[i]], s=120, color=c, marker='o',
                           edgecolors='black', linewidth=2, label=f'{lbl} pred', zorder=5)
            elif pred_exist is not None and i < len(pred_exist) and pred_exist[i] > 0.5 and pred_idx[i] >= plot_length:
                # Prediction is beyond plot bounds, show as annotation
                plt.annotate(f'{lbl} pred\n({pred_idx[i]})', xy=(plot_length/fs-0.1, signal[plot_length-1]),
                           xytext=(plot_length/fs-0.1, signal[plot_length-1] + 0.1),
                           bbox=dict(boxstyle='round,pad=0.3', facecolor=c, alpha=0.8),
                           fontsize=10, ha='right')

        # Plot ground truth if available
        if true_idx is not None and true_exist is not None:
            for i, (c, lbl) in enumerate(zip(colors, labels)):
                if true_exist[i] > 0.5 and true_idx[i] >= 0 and true_idx[i] < plot_length:
                    x = true_idx[i] / fs
                    plt.scatter(x, signal[true_idx[i]], s=80, color=c, marker='x',
                               linewidth=3, label=f'{lbl} true', zorder=6)

        plt.title(f'{model_name} - ECG Point Detection Results', fontsize=14, fontweight='bold')
        plt.xlabel('Time (s)', fontsize=12)
        plt.ylabel('Amplitude (mV)', fontsize=12)
        plt.legend(loc='upper right', ncol=5, fontsize=10, framealpha=0.9)
        plt.grid(alpha=0.3)
        plt.xlim(0, plot_length/fs)

        # Metrics panel
        plt.subplot(2, 1, 2)
        plt.axis('off')

        # Calculate metrics
        point_names = ['P', 'Q', 'R', 'S', 'T']
        point_maes = []
        point_counts = []

        for i, name in enumerate(point_names):
            if true_idx is not None and true_exist is not None and true_exist[i] > 0.5 and true_idx[i] >= 0 and pred_idx[i] >= 0:
                err_samples = abs(pred_idx[i] - true_idx[i])
                err_ms = (1000.0 * err_samples) / fs
                point_maes.append(err_ms)
                point_counts.append(1)
            else:
                point_maes.append(0.0)
                point_counts.append(0)

        # Overall metrics
        valid_maes = [mae for mae, count in zip(point_maes, point_counts) if count > 0]
        avg_mae = np.mean(valid_maes) if valid_maes else 0.0

        # Create metrics text
        metrics_text = f"""
🫀 {model_name.upper()} PREDICTION RESULTS

📊 Overall Performance:
   • Average MAE: {avg_mae:.1f} ms
   • Points Detected: {sum(point_counts)}/5

📋 Per-Point Results:
"""

        for name, mae, count in zip(point_names, point_maes, point_counts):
            if count > 0:
                if mae < 10:
                    status = "🟢 Excellent"
                elif mae < 20:
                    status = "🟡 Good"
                elif mae < 50:
                    status = "🟠 Acceptable"
                else:
                    status = "🔴 Needs Improvement"
                metrics_text += f"   {name}: {mae:.1f} ms {status}\n"
            else:
                if true_idx is not None and true_exist is not None and true_exist[point_names.index(name)] > 0.5:
                    metrics_text += f"   {name}: Not detected (ground truth exists)\n"
                else:
                    metrics_text += f"   {name}: Not detected\n"

        # Add technical details
        metrics_text += f"""
🏥 Technical Details:
   • Sampling Rate: {fs} Hz
   • Signal Length: {L/fs:.1f} seconds ({L} samples)
   • Model: {model_name}
   • Confidence Threshold: 0.5
"""

        plt.text(0.02, 0.98, metrics_text, transform=plt.gca().transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
            print(f"✓ Saved visualization: {output_path}")
        else:
            plt.show()

        plt.close()

    except Exception as e:
        print(f"✗ Error creating visualization: {e}")

def main():
    parser = argparse.ArgumentParser(description='Predict ECG points on custom files')
    parser.add_argument('--hea_file', required=True, help='Path to .hea file')
    parser.add_argument('--dat_file', required=True, help='Path to .dat file')
    parser.add_argument('--ann_file', help='Path to .i annotation file (optional)')
    parser.add_argument('--model', choices=['baseline', 'enhanced', 'both'], default='both',
                       help='Model to use (default: both)')
    parser.add_argument('--window_mode', choices=['random','center_r'], default='random',
                       help='How to pick 1.2s window (default: random)')
    parser.add_argument('--output_dir', default='custom_predictions',
                       help='Output directory for results (default: custom_predictions)')

    args = parser.parse_args()

    # Validate input files
    if not os.path.exists(args.hea_file):
        print(f"✗ HEA file not found: {args.hea_file}")
        sys.exit(1)

    if not os.path.exists(args.dat_file):
        print(f"✗ DAT file not found: {args.dat_file}")
        sys.exit(1)

    print("🫀 ECG Point Detection - Custom File Prediction")
    print("=" * 60)

    # Load ECG data
    signal, fs = load_ecg_data(args.hea_file, args.dat_file)

    # Load annotations if provided (full-record coordinates)
    true_annotations = None
    if args.ann_file:
        true_annotations = load_annotations(args.ann_file)

    # Choose a 1.2s window (600 samples) using training-like logic: centered on R-peak
    window_raw, start = select_window(signal, fs, true_annotations, mode=args.window_mode, length=600)
    print(f"✓ Selected window: samples {start}-{start+600} (centered on R-peak if available)")

    # Shift annotations into window for metrics/plotting (R at position 150 like training)
    shifted_ann = None
    if true_annotations:
        shifted_ann = shift_annotations_to_window(true_annotations[0], true_annotations[1], start, 600, r_peak_in_window=150)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each model
    models_to_run = ['baseline', 'enhanced'] if args.model == 'both' else [args.model]

    results = {}

    for model_name in models_to_run:
        print(f"\n{'='*40}")
        print(f"Running {model_name.upper()} model")
        print('='*40)

        # Load model
        model_info = load_model(model_name)
        if model_info is None:
            continue

        model, device = model_info

        # Normalize window using training scaler if available; fallback to z-score
        try:
            with open('data/scaler.pkl','rb') as f:
                sk = pickle.load(f)['scaler']
            window_norm = sk.transform(window_raw.reshape(-1,1)).ravel().astype('float32')
        except Exception:
            window_norm = (window_raw - np.mean(window_raw)) / (np.std(window_raw) + 1e-8)
            window_norm = window_norm.astype('float32')

        # Run inference on 1.2s window
        pred_idx, pred_exist, pred_prob = run_inference(model, window_norm, device)
        if pred_idx is None:
            continue

        # Store results
        results[model_name] = {
            'pred_idx': pred_idx,
            'pred_exist': pred_exist,
            'pred_prob': pred_prob
        }

        # Create visualization
        vis_path = os.path.join(args.output_dir, f'{model_name}_prediction.png')
        create_visualization(
            window_raw, fs, pred_idx, pred_exist,
            shifted_ann[0] if shifted_ann else None,
            shifted_ann[1] if shifted_ann else None,
            model_name.title(),
            vis_path
        )

        # Print results
        print(f"\n📊 {model_name.upper()} Model Results:")
        point_names = ['P', 'Q', 'R', 'S', 'T']

        print("Predictions (sample indices):")
        for i, name in enumerate(point_names):
            if pred_exist[i] > 0.5:
                time_ms = (pred_idx[i] / fs) * 1000
                print(f"   {name}: {time_ms:.1f} ms (sample {pred_idx[i]})")
            else:
                print(f"   {name}: Not detected")

        # Calculate MAE if ground truth available
        if shifted_ann:
            true_idx, true_exist = shifted_ann
            maes = []
            for i, name in enumerate(point_names):
                if true_exist[i] > 0.5 and pred_exist[i] > 0.5:
                    err_samples = abs(pred_idx[i] - true_idx[i])
                    err_ms = (1000.0 * err_samples) / fs
                    maes.append(err_ms)
                    print(f"   {name} MAE: {err_ms:.1f} ms")

            if maes:
                avg_mae = np.mean(maes)
                print(f"   Average MAE: {avg_mae:.1f} ms")

    # Save results to JSON
    results_file = os.path.join(args.output_dir, 'predictions.json')

    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for model_name, data in results.items():
        json_results[model_name] = {
            'pred_idx': data['pred_idx'].tolist(),
            'pred_exist': data['pred_exist'].tolist(),
            'pred_prob': data['pred_prob'].tolist()
        }

    if shifted_ann:
        json_results['ground_truth'] = {
            'true_idx': shifted_ann[0].tolist(),
            'true_exist': shifted_ann[1].tolist()
        }
    json_results['window'] = {'start_sample': int(start), 'length_samples': 600}

    import json
    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\n📁 Results saved to:")
    print(f"   📊 Visualizations: {args.output_dir}/*.png")
    print(f"   📋 Predictions: {results_file}")
    print(f"\n✨ Prediction complete!")

if __name__ == '__main__':
    main()
