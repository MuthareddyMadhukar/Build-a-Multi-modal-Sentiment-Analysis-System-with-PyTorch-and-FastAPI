import subprocess
import sys
import os
import shutil

def run_experiment(ablation_mode, lr, epochs=5):
    cmd = [
        "C:\\Users\\mutha\\v\\Scripts\\python.exe",
        "src/train.py",
        "--ablation_mode", ablation_mode,
        "--lr", str(lr),
        "--epochs", str(epochs)
    ]
    print(f"\n==========================================")
    print(f"Running Experiment: Mode={ablation_mode}, LR={lr}, Epochs={epochs}")
    print(f"Command: {' '.join(cmd)}")
    print(f"==========================================\n")
    
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    
    # Run the process
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"Error: Experiment failed with exit code {result.returncode}")
    else:
        print(f"Success: Experiment completed.")

def main():
    # Make sure we have checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)
    
    # Define the 5 experiments
    experiments = [
        # 1. Main multimodal model
        {"ablation_mode": "multimodal", "lr": 2e-5, "epochs": 3},
        # 2. Text-only baseline
        {"ablation_mode": "text_only", "lr": 2e-5, "epochs": 3},
        # 3. Image-only baseline
        {"ablation_mode": "image_only", "lr": 2e-5, "epochs": 3},
        # 4. Multimodal with higher learning rate
        {"ablation_mode": "multimodal", "lr": 5e-5, "epochs": 3},
        # 5. Multimodal with lower learning rate
        {"ablation_mode": "multimodal", "lr": 1e-5, "epochs": 3}
    ]
    
    for i, exp in enumerate(experiments):
        print(f"\n--- Running Experiment {i+1} of {len(experiments)} ---")
        run_experiment(exp["ablation_mode"], exp["lr"], exp["epochs"])
        
    print("\nAll experiments completed. Performing model selection...")
    
    # Copy baselines to generic names
    try:
        shutil.copy("checkpoints/best_model_text_only_lr2e-05.pt", "checkpoints/best_model_text_only.pt")
        shutil.copy("checkpoints/best_model_image_only_lr2e-05.pt", "checkpoints/best_model_image_only.pt")
        print("Successfully copied baseline checkpoints.")
    except Exception as e:
        print(f"Warning: Could not copy baseline checkpoints: {str(e)}")
        
    # Perform model selection for multimodal runs
    multimodal_lrs = [2e-5, 5e-5, 1e-5]
    best_f1 = -1.0
    best_lr = None
    
    for lr in multimodal_lrs:
        f1_path = f"checkpoints/f1_multimodal_lr{lr}.txt"
        if os.path.exists(f1_path):
            with open(f1_path, "r") as f:
                try:
                    f1 = float(f.read().strip())
                    print(f"Multimodal (LR={lr}): Validation F1 = {f1:.4f}")
                    if f1 > best_f1:
                        best_f1 = f1
                        best_lr = lr
                except ValueError:
                    pass
                    
    if best_lr is not None:
        best_checkpoint_src = f"checkpoints/best_model_multimodal_lr{best_lr}.pt"
        shutil.copy(best_checkpoint_src, "checkpoints/best_model.pt")
        shutil.copy(best_checkpoint_src, "checkpoints/best_model_multimodal.pt")
        print(f"\nSelected Best Multimodal Model: LR={best_lr} (Val F1={best_f1:.4f})")
        print(f"Copied {best_checkpoint_src} to checkpoints/best_model.pt and checkpoints/best_model_multimodal.pt")
    else:
        print("Error: Could not locate multimodal model checkpoints.")

if __name__ == "__main__":
    main()
