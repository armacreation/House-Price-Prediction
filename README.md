 # 🏡 House Price Prediction AI

A Machine Learning web application that predicts house prices based on property features using Python, Scikit-learn, and Streamlit.

## 🚀 Features

- Predicts estimated house prices.
- Takes house area, bedrooms, bathrooms, and stories as input.
- Considers parking, air conditioning, guestroom, basement, and other facilities.
- Includes furnishing status selection.
- Uses a trained Linear Regression model.
- Interactive and user-friendly Streamlit interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## 📂 Project Structure

```text
HousePricePrediction/
│
├── app.py
├── model.py
├── Housing.csv
├── house_price_model.pkl
├── feature_columns.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder:

```bash
cd HousePricePrediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train the model:

```bash
python model.py
```

5. Run the Streamlit application:

```bash
streamlit run app.py
```

## 📊 Machine Learning Model

- Algorithm: Linear Regression
- Dataset: Housing.csv
- Evaluation metrics: R² Score, MAE, and RMSE.

## 👩‍💻 Developer

**Arma Arshad**

BS Artificial Intelligence Student

GitHub: https://github.com/armacreation

---

## 📸 Application Screenshot

![House Price Prediction App](screenshot.png)
