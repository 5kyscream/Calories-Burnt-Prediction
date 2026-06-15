# 🔥 BurnFit: Calorie Burnt Prediction App

BurnFit is a machine learning web application built with **Streamlit** and **XGBoost** that estimates the number of calories burned during a workout based on physiological and exercise session metrics.

## 📊 Dataset & Model Details
The model was trained on a Kaggle dataset containing 15,000 records of physical exercises:
- **`exercise.csv`**: Contains physiological details (Gender, Age, Height, Weight, Heart Rate, Body Temperature) and duration of the exercise.
- **`calories.csv`**: Contains the target variable (Calories burned) linked via `User_ID`.

The model uses an **XGBoost Regressor** trained on a 80-20 split, achieving excellent accuracy metrics:
*   **Mean Absolute Error (MAE)**: `1.4834 kcal`
*   **R² Accuracy Score**: `99.88%`

---

## 🚀 Key Features of the Web App
1.  **Real-time Prediction**: Instantly estimates calories burned as you adjust workout parameters.
2.  **Compare with Average**: Compares your performance and parameters with the average dataset user.
3.  **Workout Insights**: Offers advice based on your heart rate training zones.
4.  **Interactive Analytics**:
    *   *Calorie Burn Distribution*: Visualizes your calorie burn relative to 15,000 historical sessions.
    *   *Duration vs. Calories*: Visualizes your exercise duration and calorie burn on a correlation scatter plot.

---

## 🛠️ How to Run Locally

### Prerequisites
- Python 3.8+ installed on your computer.

### Step 1: Clone or Download the repository
```bash
git clone https://github.com/YOUR_USERNAME/calorie-burnt-prediction.git
cd calorie-burnt-prediction
```

### Step 2: Set up a Virtual Environment
```bash
# Create a virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate it (Mac/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Training Script (Optional)
If you wish to retrain the model:
```bash
python train_model.py
```

### Step 5: Start the Streamlit Application
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to view the application.

---

## 🌐 Deploy to Streamlit Community Cloud
You can host this web application for **free** on Streamlit Community Cloud:
1.  Push this repository to your GitHub account (e.g., repository name `calorie-burnt-prediction`).
2.  Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3.  Click **"New app"**, select your repository, branch (`main`/`master`), and main file path (`app.py`).
4.  Click **"Deploy!"** and your app will be live on the web in seconds.
