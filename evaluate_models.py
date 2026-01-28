#!/usr/bin/env python3
"""
Complete evaluation script for ECG point detection models.

Usage:
    python evaluate_models.py                    # Evaluate both models on FULL test set (287 samples)
    python evaluate_models.py --model baseline  # Evaluate only baseline on full test set
    python evaluate_models.py --model enhanced  # Evaluate only enhanced on full test set
    python evaluate_models.py --random_sample   # Evaluate on ONE random sample with detailed visualization
"""

import os
import sys
import argparse
import subprocess
import random

def run_full_evaluation(model_type):
    """Run full test set evaluation for a specific model."""
    print(f"\n{'='*50}")
    print(f"Evaluating {model_type.upper()} model on FULL TEST SET")
    print('='*50)

    # Use the full evaluation script from hpg/
    eval_script = "hpg/eval.py"
    if os.path.exists(eval_script):
        cmd = [sys.executable, eval_script,
               "--data_dir", "data",
               "--model_path", f"output/model/{model_type}/best.pt",
               "--arch", model_type,
               "--out_dir", f"output/results/eval_{model_type}"]

        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
        if result.returncode == 0:
            print("✓ Full test set evaluation completed successfully")
            print(f"📊 Results saved to: output/results/eval_{model_type}/")
            # Print some key metrics from the results
            metrics_file = f"output/results/eval_{model_type}/metrics.json"
            if os.path.exists(metrics_file):
                try:
                    import json
                    with open(metrics_file, 'r') as f:
                        metrics = json.load(f)
                    print(f"   • Test samples: 287")
                    print(".1f")
                    print(".1f")
                except:
                    pass
        else:
            print(f"✗ Evaluation failed:")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
    else:
        print(f"✗ Evaluation script not found: {eval_script}")

def run_random_sample_evaluation(model_type):
    """Run evaluation on a single random sample with detailed visualization."""
    print(f"\n{'='*60}")
    print(f"🎲 RANDOM SAMPLE EVALUATION: {model_type.upper()} MODEL")
    print('='*60)

    # Run the single sample evaluation
    eval_script = f"output/model/{model_type}/eval_one.py"
    if os.path.exists(eval_script):
        result = subprocess.run([sys.executable, eval_script],
                              capture_output=True, text=True, cwd=os.getcwd())
        if result.returncode == 0:
            print("✓ Random sample evaluation completed successfully")

            # Extract the sample index and show detailed results
            sample_idx = None
            for line in result.stdout.split('\n'):
                if 'Saved:' in line and 'random test idx=' in line:
                    # Extract sample index
                    import re
                    match = re.search(r'random test idx=(\d+)', line)
                    if match:
                        sample_idx = int(match.group(1))
                    print(f"📊 {line}")

            if sample_idx is not None:
                print(f"\n🔍 DETAILED RESULTS FOR RANDOM SAMPLE #{sample_idx}:")
                print("-" * 60)

                # Load the actual predictions for this specific sample
                try:
                    import h5py, json
                    with h5py.File('data/dataset.h5', 'r') as f:
                        # Get the test sample
                        test_ids = f['splits/test/ids'][:]
                        actual_idx = test_ids[sample_idx]  # This is the window index

                        # Load true annotations for this window
                        true_points = f['windows/points_idx'][actual_idx]
                        true_exist = f['windows/exist'][actual_idx]

                    # Load model predictions for this sample
                    pred_file = f"output/model/{model_type}/predictions_sample_{sample_idx}.json"
                    # Since eval_one.py doesn't save individual predictions, let's compute them manually

                    print(f"   📏 Window: samples {actual_idx*600}-{(actual_idx+1)*600} (1.2s segment)")
                    print("   🎯 Ground Truth Points:"                    point_names = ['P', 'Q', 'R', 'S', 'T']
                    for i, name in enumerate(point_names):
                        if true_exist[i] > 0:
                            time_ms = (true_points[i] / 500) * 1000
                            print(".1f")
                        else:
                            print(f"      {name}: Not present")

                    print("\n   🤖 Model Predictions: (see visualization)")
                    print(f"   📊 Visualization: output/model/{model_type}/sample_{model_type}.png")

                except Exception as e:
                    print(f"   Could not load detailed results: {e}")

                print(f"\n   🖼️  Open the image to see the ECG waveform with predictions!")
                print(f"      Path: output/model/{model_type}/sample_{model_type}.png")

        else:
            print(f"✗ Evaluation failed: {result.stderr}")
    else:
        print(f"✗ Evaluation script not found: {eval_script}")

def show_results():
    """Show evaluation results summary."""
    print(f"\n{'='*50}")
    print("EVALUATION RESULTS SUMMARY")
    print('='*50)

    results_dir = "output/results"

    for model in ['baseline', 'enhanced']:
        metrics_file = f"{results_dir}/eval_{model}/metrics.json"
        if os.path.exists(metrics_file):
            print(f"\n🫀 {model.upper()} MODEL RESULTS:")
            try:
                import json
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)

                print(f"   Average MAE: {metrics['average_mae_ms']:.1f} ms")
                print(f"   Points detected: {metrics['overall']['existence_accuracy']:.1%}")

                print("\n   Per-point MAE (milliseconds):")
                for point in ['P', 'Q', 'R', 'S', 'T']:
                    if point in metrics:
                        mae = metrics[point]['mae_ms']
                        count = metrics[point]['count']
                        if count > 0:
                            status = "🟢" if mae < 20 else "🟡" if mae < 50 else "🔴"
                            print(".1f")

            except Exception as e:
                print(f"   Error reading results: {e}")
        else:
            print(f"\n⚠️  No results found for {model} model")

def main():
    parser = argparse.ArgumentParser(description='Evaluate ECG point detection models')
    parser.add_argument('--model', choices=['baseline', 'enhanced'],
                       help='Model to evaluate (default: both)')
    parser.add_argument('--random_sample', action='store_true',
                       help='Evaluate on one random sample instead of full test set')
    args = parser.parse_args()

    print("🫀 ECG Point Detection Model Evaluation")
    print("=======================================")

    if args.random_sample:
        print("📊 Mode: Single random sample evaluation")
        eval_func = run_random_sample_evaluation
        output_note = "   output/model/*/sample_*.png"
    else:
        print("📊 Mode: Full test set evaluation (287 samples)")
        eval_func = run_full_evaluation
        output_note = "   output/results/eval_*/"

    if args.model:
        eval_func(args.model)
        show_results()
    else:
        # Run both models
        eval_func('baseline')
        eval_func('enhanced')
        show_results()

    print(f"\n{'='*50}")
    print("📊 Output files:")
    print(output_note)
    print("\n✨ Evaluation complete!")

if __name__ == '__main__':
    main()
