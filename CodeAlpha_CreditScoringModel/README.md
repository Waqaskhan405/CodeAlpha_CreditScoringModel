# CodeAlpha_CreditScoringModel

This repository contains a complete Machine Learning Credit Scoring Model built using Python. The model predicts whether a person is creditworthy or not based on their financial history and personal information. This project is a deliverable for the CodeAlpha internship.

## Project Structure

- `generate_dataset.py`: Script to generate a synthetic dataset (`credit_dataset.csv`) containing financial history and personal info.
- `credit_dataset.csv`: The dataset used for training and testing.
- `credit_scoring_pipeline.py`: The main machine learning pipeline script. It handles data preprocessing, exploratory data analysis (EDA), model training, evaluation, and saves the best model.
- `app.py`: A Streamlit web application that serves as the prediction system where users can input financial data and receive a creditworthiness prediction.
- `requirements.txt`: List of Python dependencies.
- `visualizations/`: Directory containing EDA visualizations generated during the pipeline execution.
- `*.pkl`: Serialized model (`best_model.pkl`), scaler (`scaler.pkl`), and encoders used for predictions.
- `Project_Report.md`: Detailed documentation and report of the project.

## Technologies Used

- Python
- Pandas & NumPy for data manipulation
- Matplotlib & Seaborn for data visualization
- Scikit-Learn for machine learning
- Streamlit for the web application UI

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/CodeAlpha_CreditScoringModel.git
   cd CodeAlpha_CreditScoringModel
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Dataset (Optional if already present):**
   ```bash
   python generate_dataset.py
   ```

4. **Run the ML Pipeline:**
   This will train the models, generate visualizations, and save the best model.
   ```bash
   python credit_scoring_pipeline.py
   ```

5. **Run the Streamlit Prediction App:**
   ```bash
   streamlit run app.py
   ```

## Models Evaluated

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier (Selected as the best performing model based on F1-Score)

## Evaluation Metrics

The models are evaluated using:
- Accuracy Score
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

## Deliverables Checklist

- [x] Source code
- [x] Trained ML model
- [x] README.md
- [x] Dataset
- [x] Project report/documentation
- [ ] LinkedIn project video explanation (To be completed by the intern)

---
*Developed for CodeAlpha Internship Program*
