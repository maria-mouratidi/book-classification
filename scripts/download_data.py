#!/usr/bin/env python3
"""
Download book covers dataset from Kaggle.

Usage: python scripts/download_data.py

Requirements:
- kaggle package: pip install kaggle
- API credentials in ~/.kaggle/kaggle.json
"""

import os
import subprocess
import zipfile

def main():
    dataset = "lukaanicin/book-covers-dataset"
    data_dir = "data/raw"
    
    # Create directory
    os.makedirs(data_dir, exist_ok=True)
    
    # Download dataset
    print(f"Downloading {dataset}...")
    cmd = f"kaggle datasets download -d {dataset} -p {data_dir}"
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print("Download failed. Check Kaggle API setup.")
        return 1
    
    # Extract zip
    zip_file = f"{data_dir}/book-covers-dataset.zip"
    if os.path.exists(zip_file):
        print("Extracting...")
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        os.remove(zip_file)
    
    print("Download complete.")
    return 0

if __name__ == "__main__":
    exit(main())