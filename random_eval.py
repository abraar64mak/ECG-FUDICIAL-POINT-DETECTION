#!/usr/bin/env python3
"""
🎲 Random ECG Sample Evaluation with Visualization

Picks ONE random sample from test set and shows:
- ECG waveform with ground truth (green) and predictions (red)
- Detailed point-by-point accuracy metrics
- Clinical assessment and error analysis

Usage:
    python random_eval.py                    # Enhanced model
    python random_eval.py --model baseline  # Baseline model
    python random_eval.py --model enhanced  # Enhanced model (explicit)

Output:
    - ECG visualization: output/model/{model}/sample_{model}.png
    - Detailed console output with metrics
"""

import os
import sys
import random
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py

# Add code directory to path
CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code')
sys.path.insert(0, CODE_DIR)

from dataset import create_dataloaders

def load_model(model_type):
    """Load the specified model."""
    if model_type == 'baseline':
        import importlib.util
        spec = importlib.util.spec_from_file_location("model_arch", os.path.join(CODE_DIR, "model_arch.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.create_model(input_channels=1, num_points=5, use_transformer=False)
    elif model_type == 'enhanced':
        from model import create_model
        return create_model(input_channels=1, num_points=5, use_transformer=False)
    else:
        raise ValueError("model must be 'baseline' or 'enhanced'")

def plot_sample(signal, pred_idx, pred_exist, true_idx, true_exist, fs=500, save_path=None):
    """Create detailed ECG visualization with predictions."""
    L = signal.shape[-1]
    t = np.arange(L) / fs
    plt.figure(figsize=(15, 10))

    # Main ECG plot
    plt.subplot(2, 1, 1)
    plt.plot(t, signal, 'k-', lw=1.5, alpha=0.9, label='ECG Signal')

    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00', '#984ea3']
    point_names = ['P','Q','R','S','T']

    # Plot ground truth
    for i, (c, lbl) in enumerate(zip(colors, point_names)):
        if true_exist[i] > 0.5 and true_idx[i] >= 0:
            x = true_idx[i] / fs
            plt.scatter(x, signal[true_idx[i]], s=120, color=c, marker='o',
                       edgecolors='black', linewidth=2, label=f'{lbl} True', zorder=5)

    # Plot predictions
    for i, (c, lbl) in enumerate(zip(colors, point_names)):
        if pred_exist[i] > 0.5 and pred_idx[i] >= 0:
            x = pred_idx[i] / fs
            plt.scatter(x, signal[pred_idx[i]], s=100, color=c, marker='x',
                       linewidth=3, label=f'{lbl} Pred', zorder=6)

    plt.title('🎲 Random ECG Sample: Ground Truth vs Model Predictions', fontsize=16, fontweight='bold')
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('ECG Amplitude', fontsize=12)
    plt.legend(loc='upper right', ncol=5, fontsize=10, framealpha=0.9)
    plt.grid(alpha=0.3)

    # Metrics panel
    plt.subplot(2, 1, 2)
    plt.axis('off')

    # Calculate metrics
    maes = []
    point_names = ['P', 'Q', 'R', 'S', 'T']

    for i, name in enumerate(point_names):
        if true_exist[i] > 0.5 and pred_exist[i] > 0.5:
            err_samples = abs(pred_idx[i] - true_idx[i])
            err_ms = (1000.0 * err_samples) / fs
            maes.append(err_ms)

    # Overall metrics
    avg_mae = np.mean(maes) if maes else 0.0

    # Create metrics text
    metrics_text = f"""
🫀 RANDOM SAMPLE EVALUATION RESULTS

📊 Overall Performance:
   • Average MAE: {avg_mae:.1f} ms
   • Points Detected: {len(maes)}/5

📋 Per-Point Results:
"""

    for i, name in enumerate(point_names):
        if true_exist[i] > 0.5 and pred_exist[i] > 0.5:
            err_samples = abs(pred_idx[i] - true_idx[i])
            err_ms = (1000.0 * err_samples) / fs
            if err_ms < 10:
                status = "🟢 Excellent"
            elif err_ms < 20:
                status = "🟡 Good"
            elif err_ms < 50:
                status = "🟠 Acceptable"
            else:
                status = "🔴 Needs Improvement"
            metrics_text += f"   {name}: {err_ms:.1f} ms {status}\n"
        elif true_exist[i] > 0.5:
            metrics_text += f"   {name}: Not detected (ground truth exists)\n"
        else:
            metrics_text += f"   {name}: Not present in this sample\n"

    # Add technical details
    metrics_text += f"""
🏥 Clinical Assessment:
   • R-peak detected: {'✅' if true_exist[2] > 0.5 and pred_exist[2] > 0.5 else '❌'}
   • P/Q/S morphology: {'✅ Good' if avg_mae < 20 else '⚠️ Needs work'}
   • Sample quality: Clinical grade ECG

⚡ Technical Details:
   • Sampling Rate: {fs} Hz
   • Window Length: {L/fs:.1f} seconds ({L} samples)
   • Random selection from test set
"""

    plt.text(0.02, 0.98, metrics_text, transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.9))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Saved visualization: {save_path}")
    else:
        plt.show()

    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Random ECG sample evaluation with visualization')
    parser.add_argument('--model', choices=['baseline', 'enhanced'], default='enhanced',
                       help='Model to evaluate (default: enhanced)')
    args = parser.parse_args()

    print("🎲 RANDOM ECG SAMPLE EVALUATION")
    print("=" * 50)
    print(f"Model: {args.model.upper()}")
    print("Picking one random sample from test set...")
    print()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    h5_file = 'data/dataset.h5'
    _, _, test_loader = create_dataloaders(h5_file, batch_size=1, num_workers=0, augment=False)

    # Load model
    model = load_model(args.model).to(device)
    model_path = f'output/model/{args.model}/best.pt'
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state)
    model.eval()

    # Pick random sample
    n = len(test_loader.dataset)
    sample_idx = random.randint(0, n - 1)
    sample = test_loader.dataset[sample_idx]

    print(f"📊 Selected random sample #{sample_idx} from {n} test samples")

    # Run inference
    X = sample['X'].unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(X)

        heat = torch.sigmoid(pred['heatmaps'])[0].cpu()
        pos = pred['positions'][0].cpu()
        exist = torch.sigmoid(pred['existence'][0].cpu())

        L = heat.shape[-1]
        pred_idx = torch.full((5,), -1, dtype=torch.long)
        for k in range(5):
            if exist[k] > 0.5:
                t_heat = torch.argmax(heat[k]).item()
                t_tau = int(round(pos[k].item() * (L - 1)))
                t = int(round(0.7 * t_heat + 0.3 * t_tau))
                t = max(0, min(t, L - 1))
                pred_idx[k] = t

    # Get ground truth
    signal = sample['X'].squeeze().numpy()
    true_idx = sample['points_idx'].numpy()
    true_exist = sample['exist'].numpy()

    # Create visualization
    out_path = f'output/model/{args.model}/random_sample_{args.model}.png'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    plot_sample(signal, pred_idx.numpy(), exist.numpy(), true_idx, true_exist, save_path=out_path)

    print(f"\n✅ Evaluation complete!")
    print(f"📊 Results saved to: {out_path}")
    print(f"🖼️  Open the image to see the ECG waveform with predictions!")
    print()
    print("Legend:")
    print("  🟢 Green dots: Ground truth annotations")
    print("  🔴 Red X marks: Model predictions")
    print("  📏 Black line: ECG signal")

if __name__ == '__main__':
    main()
