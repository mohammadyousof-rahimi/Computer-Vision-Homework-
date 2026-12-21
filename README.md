# Computer Vision Homework

This repository contains two practical computer-vision projects:

1. **Content-Based Image Retrieval (CBIR)** using HSV color histograms and optional ORB features.
2. **2D Constant-Velocity Kalman Filter** using OpenCV, including noisy measurements, Q/R experiments, missing measurements, and a discussion of Particle Filters.

## Requirements

- Python 3.9 or newer
- Install dependencies:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
```

## Project 1: CBIR

Go to the project folder and run:

```bash
cd Project-1-CBIR
python cbir.py
```

The script creates a reproducible synthetic database of 30 images (six visual categories, five images per category), extracts HSV histograms, compares histogram similarity methods, runs five queries, calculates Precision@5, and saves retrieval examples and a CSV report.

Run the optional ORB experiment:

```bash
python orb_retrieval.py
```

The generated images are synthetic examples for demonstrating the retrieval pipeline. They are not a real-world benchmark dataset.

## Project 2: Kalman Filter

```bash
cd ../Project-2-Kalman-Filter
python kalman_filter.py
```

The script simulates a moving object, adds noisy position measurements, tests two Q/R configurations, removes five consecutive measurements, and saves trajectory plots and CSV files.

## Output

Each project creates an `results/` and `screenshots/` folder when run. Figures can be included in the submitted report.

## Important

Results depend on the generated synthetic data and random seed. The experiment is designed for learning and demonstrating the required algorithms, not for claiming state-of-the-art performance.
