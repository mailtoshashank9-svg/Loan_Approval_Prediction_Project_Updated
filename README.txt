LOAN APPROVAL PREDICTION USING MACHINE LEARNING
================================================

PROJECT OVERVIEW
----------------
This project demonstrates supervised binary classification for
loan approval prediction using the historical Loan Approval dataset.

The original Jupyter notebook contains the exploratory data analysis,
preprocessing, model training, model comparison and hold-out evaluation.
The Streamlit application is a separate user interface that calls
the reusable model functions in backend.py.

PROJECT STRUCTURE
-----------------
Loan_Approval_Prediction_Project/
|
|-- app.py
|-- backend.py
|-- requirements.txt
|-- README.txt
|-- download_dataset.bat
|
|-- data/
|   |-- DATASET_DOWNLOAD_INSTRUCTIONS.txt
|   |-- loan_approval_dataset.csv     (download this before running)
|
|-- notebooks/
    |-- loan_approval_demo_eda_and_models.ipynb

IMPORTANT: ORIGINAL NOTEBOOK
----------------------------
The notebook in the notebooks folder is the exact file supplied by
the project owner. It is copied without changes.

The notebook's dataset-loading cell reads the CSV from the public
GitHub URL. The Streamlit app/backend instead reads a local copy from
the data folder.

DATASET SETUP
-------------
1. Open the data folder.
2. Run download_dataset.bat from the project root by double-clicking it.
   Alternatively, download the CSV from this URL:

   https://raw.githubusercontent.com/SrivastavaKhushboo/Loan-Eligibilty-Prediction/main/dataset.csv

3. Save/rename the downloaded file as:

   data\loan_approval_dataset.csv

The dataset should contain 614 labelled records and 13 columns,
including Loan_Status. Do not use an unrelated CSV.

INSTALLATION (WINDOWS)
----------------------
1. Install Python 3.10 or newer.
2. Extract the project ZIP.
3. Open Command Prompt in the extracted project folder.
4. Install the libraries:

   py -m pip install -r requirements.txt

5. Download the local dataset using download_dataset.bat.
6. Start the application:

   py -m streamlit run app.py

The application should open at:

   http://localhost:8501

Press Ctrl+C in Command Prompt to stop the application.

HOW THE APP WORKS
-----------------
1. app.py displays the applicant form.
2. backend.py loads the local CSV.
3. backend.py applies median imputation and standard scaling to
   numerical fields.
4. backend.py applies most-frequent imputation and one-hot encoding
   to categorical fields.
5. Logistic Regression predicts Y (approved) or N (not approved).
6. app.py displays the prediction and estimated approval probability.

MODEL AND EVALUATION NOTE
-------------------------
The notebook evaluates Logistic Regression and Random Forest using
an 80:20 stratified split (491 training records, 123 test records).

The recorded results in the supplied notebook are:

Logistic Regression:
Accuracy: 0.862
Precision (approved): 0.840
Recall (approved): 0.988
F1-score (approved): 0.908

Random Forest:
Accuracy: 0.829
Precision (approved): 0.840
Recall (approved): 0.929
F1-score (approved): 0.883

Logistic Regression was selected as the better model for this
particular test split.

The Streamlit application retrains Logistic Regression on all
labelled dataset records for prediction. The 86.2% figure belongs
to the notebook's separate hold-out evaluation, not a live accuracy
calculation performed by the app.

LIMITATIONS
-----------
This is an educational prototype based on a small historical dataset.
The estimated probability is not a guarantee of approval. The model
should not be used for actual lending decisions.
