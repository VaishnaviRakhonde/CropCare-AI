# CropCare AI

Responsive Flask web app for crop-leaf disease classification, user accounts and scan history.

## 1. Setup (Windows / Anaconda / Python)
Create and activate an environment (Python 3.10 or 3.11 is recommended for broad TensorFlow compatibility):

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Download PlantVillage from Kaggle
1. Sign in to Kaggle and open https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
2. In Kaggle account settings, create an API token and download `kaggle.json`.
3. Put the token in `%USERPROFILE%\.kaggle\kaggle.json` on Windows. Keep it private; never upload it to GitHub or share it.
4. In a terminal with the project environment active:

```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p dataset_download --unzip
```

5. Find the folder containing the class subfolders (for example `PlantVillage` or `color`) and copy/rename that folder to `dataset`. The `dataset` folder must directly contain one folder per class, such as `Apple___Apple_scab`, `Apple___healthy`, etc.

Expected:
```
dataset/
  Apple___Apple_scab/
  Apple___Black_rot/
  Apple___healthy/
  ...
```

## 3. Train the model
```bash
python train_model.py
```
Training may take time. GPU/Colab is recommended for a large dataset. The script creates `models/crop_disease_model.keras` and `models/class_names.txt`.

## 4. Run the website
```bash
python app.py
```
Open http://127.0.0.1:5000

Register an account, log in, then open Disease detection and upload a leaf image.

## Important notes
- Real predictions require successful dataset download and model training. The app deliberately does not invent a prediction when the model is missing.
- PlantVillage images are largely captured in controlled conditions; real field images can perform differently. Test with field images and report measured validation/test accuracy honestly.
- Advisory text is general educational guidance, not a diagnosis or pesticide prescription. Consult local agricultural extension experts and follow local product labels.
- Before public deployment: set a strong `CROPCARE_SECRET`, disable Flask debug mode, use HTTPS, add CSRF protection, rate limiting, image retention/deletion controls, and production-grade database/storage.
