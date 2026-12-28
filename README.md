# Hyperspectral Dry Matter Prediction

A desktop application for exploring hyperspectral data and predicting Dry Matter (DM) values from spectral measurements using machine-learning regression models.

The application provides a graphical workflow to load labelled training data, train a regression model, evaluate its performance, predict Dry Matter values for unknown samples, and export the predictions to CSV.

> **Important:** The application also calculates a *relative purity index* from the Dry Matter range in the training data. This is a derived indicator, not a direct laboratory measurement of material purity. Do not interpret it as a validated purity measurement.

## Features

- Desktop GUI built with CustomTkinter.
- Import labelled training data from CSV.
- Import unknown samples from CSV.
- Train and compare supported regression approaches:
  - Support Vector Regression (SVR) with an RBF kernel
  - Partial Least Squares (PLS) Regression
  - 1D Convolutional Neural Network (1D-CNN), when TensorFlow is installed
- Evaluate regression performance using:
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - R-squared (R²)
- Predict Dry Matter values for unknown samples.
- View spectral data plots when Matplotlib is available.
- Export prediction results to a CSV file.
- Stop an ongoing operation and reset the application interface.

## Project structure

```text
Hyperspectral-Dry-Matter-Regression/
├── Hyperspectral_GUI.py
├── README.md
├── requirements.txt
├── .gitignore
└── assets/
    └── screenshots
```

Add the screenshot only after capturing the application yourself. The `assets` folder is optional.

## Requirements

- Python 3.9 or later is a reasonable starting point; package compatibility may vary by Python version and operating system.
- pip
- Windows, macOS, or Linux desktop environment

The SVR and PLS workflows use the packages in `requirements.txt`. TensorFlow is optional and is needed only for the 1D-CNN option.

## Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/ShantanuVT/Hyperspectral-Regression-GUI.git
   ```

2. Move into the project folder:

   ```bash
   cd Hyperspectral-Regression-GUI
   ```

3. (Recommended) Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install the main dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. To enable the 1D-CNN option, install the optional dependency:

   ```bash
   python -m pip install -r requirements-optional.txt
   ```

   TensorFlow installation support depends on your Python version and operating system. If installation fails, use the SVR or PLS models.

## Run the application

Run the following command from the project folder:

```bash
python hyperspectral_gui.py
```

## Input CSV format

### 1. Training dataset

The training CSV must contain:

- `ID` — sample identifier
- `Dry Matter` — known target value for each training sample
- Spectral columns — numeric wavelength/band measurements used as model inputs

Example layout (illustrative column names and values only):

| ID | Dry Matter | Band_1 | Band_2 | Band_3 |
|---|---:|---:|---:|---:|
| Sample_001 | 12.5 | 0.12 | 0.18 | 0.21 |
| Sample_002 | 15.2 | 0.15 | 0.20 | 0.25 |

Replace the illustrative band names with the actual spectral column names in your dataset.

### 2. Unknown-sample dataset

The unknown-sample CSV must contain:

- `ID` — sample identifier
- The same spectral columns used by the training dataset

It should not contain a `Dry Matter` target column.

**Important:** The unknown dataset must have the same spectral feature columns as the training dataset, with matching names and compatible data. The application expects the spectral input layout to match.

## Workflow

1. Prepare the labelled training CSV and unknown-sample CSV.
2. Open the application.
3. Load the training dataset.
4. Load the unknown-sample dataset.
5. Select and train one of the available regression models.
6. Review the model evaluation metrics.
7. Run prediction for the unknown samples.
8. Export the prediction results as a CSV file.

The application uses a train/test split to report holdout performance, then fits the final model using the full training dataset before predicting unknown samples.

## Understanding the output

- **Predicted Dry Matter:** The model's estimated Dry Matter value for an unknown sample.
- **MAE:** Average absolute difference between actual and predicted target values on the evaluation split. Lower is generally better.
- **MSE:** Average squared prediction error on the evaluation split. Lower is generally better.
- **R²:** A measure of how well the model explains variation in the evaluation target values. Interpret it together with the dataset size and other metrics.
- **Relative purity index:** A value derived from the training Dry Matter range. It is not a direct measurement of purity and should not be treated as a validated material classification without independent validation.

Model metrics depend on the dataset, preprocessing, sample distribution, and train/test split. They are not a guarantee of performance on new samples.

## Limitations and responsible use

- Predictions depend on the quality, representativeness, and consistency of the training data.
- Training and unknown datasets must use compatible spectral bands and column names.
- Results should be validated against suitable reference measurements before scientific, industrial, or operational use.
- The relative purity index is a derived indicator, not a laboratory purity test.
- No pretrained model is included; models are trained from the data loaded into the application.

## Technologies used

- Python
- CustomTkinter
- NumPy
- Pandas
- scikit-learn
- Matplotlib (optional plotting support)
- TensorFlow / Keras (optional 1D-CNN support)

## Screenshots

Add genuine screenshots of the running application here. For example:

```markdown
![Application interface](assets/Main look (after launch).png)
```

Do not add sample results or screenshots unless they are from an actual run of the project. Remove this section if you do not have screenshots yet.

## Data and report

Do not commit raw research data, confidential project material, institutional documents, or the full project report unless you have permission to publish them. If the report contains restricted information, keep it private and create a separate, sanitized project summary for this repository.

## Author

**YOUR NAME**

Add your GitHub profile or other professional links here if you want them public.

## License

No license is specified yet. Add a license only after confirming that you own the code or have permission to distribute it under that license. Without a license, others do not automatically receive permission to reuse, modify, or redistribute the code.
