import os
import time
import psutil

def check_training_process():
    """Check if the training process is still running"""
    # Look for python processes running train_model.py
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if process.info['cmdline'] and 'train_model.py' in ' '.join(process.info['cmdline']):
                print(f"Training process is still running (PID: {process.info['pid']})")
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    
    print("Training process not found or has completed")
    return False

if __name__ == "__main__":
    check_training_process()