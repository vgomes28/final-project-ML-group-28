<div align="center">

# 🛒 Everything & Then Some: Predicting Repeat Purchases

**Will a customer buy again within 90 days?**

![Python](https://img.shields.io/badge/Python-047857?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-047857?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-047857?style=flat-square&logo=streamlit&logoColor=white)

### [▶ Open the app](https://ml-group28-repeat-purchase.streamlit.app/)

Project developed for the **Machine Learning** course at **NOVA IMS**, 2026/2027 · Group 28

</div>

---

## About the project

Everything & Then Some is a wholesaler whose customers have very different purchasing habits. Using its transaction and customer data, we predict whether a purchase will be followed by another one from the same customer within 90 days, and study for which customers the model works and for which it does not.

## Final model

**Logistic regression** with 16 features and a decision threshold of 0.40, assessed on five chronological validation folds with a 90-day gap between training and validation.

| | F1 | Precision | Recall |
|---|:---:|:---:|:---:|
| **Final model** | **0.772** | 0.71 | 0.85 |
| Always predicting a repeat purchase | 0.721 | 0.56 | 1.00 |

**What we learned**

- The purchase history is the most useful information: without it, the F1 falls by about 0.05.
- The model is less reliable for customers with little recent history, and changing the model did not solve this.
- The probabilities are well calibrated, so they can be used to rank customers.

## The app

A small Streamlit app shows how the store could use the final model at the counter. From the customer ID and today's receipt, it estimates the probability of a return within 90 days, decides if the customer receives a coupon, and writes a short report for the managers.

## Contents

| File or folder | Content |
|---|---|
| 📓 `Notebook nr1 - Group 28.ipynb` | Data exploration |
| 📓 `Notebook nr2 - Group 28.ipynb` | Cleaning and feature engineering |
| 📓 `Notebook nr3 - Group 28.ipynb` | Feature selection, models and Kaggle submission |
| 📓 `Notebook nr4 - Group 28.ipynb` | Open-ended section: results by type of customer, and the app |
| 📁 `data/` | Original data and the files created by the notebooks |
| 📁 `app/` | Code and files of the Streamlit app |

## How to run

**1. Install the packages**

```bash
pip install jupyter numpy pandas scipy matplotlib seaborn joblib streamlit scikit-learn==1.9.0
```

**2. Run the four notebooks in order, from 1 to 4.** Notebooks 3 and 4 use files created by the earlier ones.

**3. Open the app on your computer (optional)**, from the main folder:

```bash
streamlit run app/app.py --theme.base light --theme.primaryColor "#047857"
```

## Group 28

| Member | Student number |
|---|---|
| Daniel da Cruz | 20260560 |
| Helena Miguéis | 20260561 |
| José Cabral | 20260575 |
| Vítor Gomes | 20260636 |

---

<div align="center">

Machine Learning · NOVA Information Management School (NOVA IMS) · 2026/2027

</div>
