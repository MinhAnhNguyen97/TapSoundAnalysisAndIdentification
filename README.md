# Sound and Force Signal Analysis Using Machine Learning

## Project Overview

This project uses signal processing and machine learning to analyze tap signals recorded through microphone and force channels. The goal is to identify different types of tap recordings based on their sound and signal characteristics.

The project uses the Fast Fourier Transform (FFT) to extract frequency information and a Random Forest classifier to classify the signals.

## Dataset

The dataset contains 2,184 tap events from six CSV files, covering three recording groups (VC, f70 and ubk), each with a microphone and force channel.

## Project Workflow

1. Detect individual taps in audio recordings.
2. Use FFT to extract important frequency information from each tap.
3. Extract numerical features and save them in CSV files.
4. Combine and prepare the six datasets for machine learning.
5. Train a Random Forest classifier to distinguish six recording categories.
6. Evaluate the model and identify the most important features.

## Features Used

| Feature | Description |
|---|---|
| Onset time | When a tap occurs |
| Tap interval | Time between consecutive taps |
| Peak amplitude | Maximum absolute signal amplitude |
| Spectral centroid | Center of the signal's frequency distribution |
| Dominant frequencies | Up to five prominent frequency peaks |
| Frequency magnitudes | Strength of the selected frequency peaks |

## Results

The Random Forest model using 14 numerical features achieved the following results on the held-out test set:

| Metric | Result |
|---|---:|
| Accuracy | 90.85% |
| Macro precision | 0.91 |
| Macro recall | 0.91 |
| Macro F1 score | 0.91 |

Spectral centroid, the strongest retained frequency peak, and peak amplitude were the three most important features according to the model.

An initial model achieved 100% accuracy but included analysis timestamps that could reveal the class labels. Those results were excluded from the main performance claims. The reported 90.85% accuracy comes from a split of individual taps, so further testing on independent recordings is needed.

## Technologies Used

- Python, NumPy and Pandas
- Librosa and SciPy for signal processing
- Scikit-learn for machine learning
- Matplotlib for visualization
- Jupyter Notebook and Google Colab

## Project Files

| File | Purpose |
|---|---|
| `FFTfile.py` | Detects taps and extracts signal features from WAV recordings |
| `Sound Analysis.ipynb` | Prepares data, trains models and evaluates results |
| Six CSV files | Extracted and labeled tap features |

## How to Run

Install the required libraries:

```bash
pip install numpy pandas librosa scipy scikit-learn matplotlib jupyter
```

Open `Sound Analysis.ipynb` in Google Colab and place the six CSV files in the Google Drive folder `CSV for Audio files`. Run the notebook cells in order. For local Jupyter use, replace the Google Drive setup and dataset paths with local paths.

To extract features from a new recording, update `AUDIO_FILE` and `OUTPUT_CSV` in `FFTfile.py` and run `python FFTfile.py`. Original WAV recordings are not included. Newly generated CSVs need class labels and a delimiter compatible with the notebook before classification.

## Future Improvements

Collect more independent recordings, test the model on unseen recording sessions, and improve classification through feature selection and hyperparameter tuning.
