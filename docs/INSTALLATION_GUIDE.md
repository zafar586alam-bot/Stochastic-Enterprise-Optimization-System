# Installation Guide

## Prerequisites
- Python 3.11+ (tested on Python 3.14)
- No GPU or commercial optimization solvers required (uses CPU PyTorch and open-source HiGHS).

## Setup Instructions

1. Navigate to the project root:
   ```powershell
   cd "c:\Users\pc\OneDrive\Desktop\stochastic optimization folder"
   ```

2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(If your `C:` drive has limited space, you may place the virtual environment on another drive such as `E:\stochopt_venv`.)*

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Verify installation with pytest:
   ```powershell
   pytest
   ```
