# 🚀 Astronauts Statistical Analysis

Statistical analysis applied to a dataset of astronaut missions — from exploratory analysis through predictive modeling.

---

### 📌 Dataset

Historical data on astronaut missions sourced from [TidyTuesday (July 2020)](https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-07-14/astronauts.csv).

- **1,277 rows** — one record per astronaut–mission pair
- **24 variables** — covering demographics, mission details, flight hours, and EVA activity
- **Target variable:** `hours_mission` — total duration of the mission in hours

---

### 🔍 Project Structure

```text
Astronauts-Statistical-Analysis/
  data/
    astronauts.csv
  output/               # Generated plots, metrics and predictions
  ejercicio1_descriptivo.py
  ejercicio2_inferencia.py
  requirements.txt
  README.md
```

---

### 📊 Exercise 1 — Exploratory & Descriptive Analysis

Full statistical characterization of the dataset:

- **Structural summary:** shape, data types, memory usage, null values
- **Feature engineering:** derived variables `age` (age at mission) and `years_since_selection` (experience proxy)
- **Descriptive statistics:** mean, median, IQR, skewness and kurtosis for all numeric variables
- **Outlier detection** via IQR method — `hours_mission` shows 21.8% outliers, preserved as structurally meaningful
- **Distribution plots:** histograms, boxplots by nationality and occupation
- **Categorical analysis:** gender (88.8% male), nationality (66.9% USA), occupation (39% Mission Specialist)
- **Correlation heatmap:** `total_hrs_sum` (r=0.70), `eva_hrs_mission` (r=0.38) and `year_of_mission` (r=0.38) show the strongest correlation with the target

**Key insight:** Mission duration is strongly right-skewed. A small number of long-duration missions (ISS rotations, Mir stays) pull the mean well above the median (1,051h vs. 261h).

---

### 🤖 Exercise 2 — Predictive Modeling with Scikit-Learn

Two modeling approaches on the same dataset:

**Linear Regression**
- Preprocessing: One-Hot Encoding for categoricals, StandardScaler for numerics
- Results on test set: MAE = 798.9h · RMSE = 1,167h · R² = 0.556
- Finding: mission role is the strongest predictor; more recent missions tend to be longer; residuals show heteroscedasticity, suggesting a log-transform or tree-based model would improve fit

**Logistic Regression (classification)**
- `hours_mission` binned into 4 duration categories (short / medium / long / very long)
- Improved stability over the regression approach; majority class assigned correctly in most cases

**Bonus — Artemis II prediction**
Applied both models to the real crew of the [Artemis II mission](https://www.nasa.gov/artemis-ii/). The regression model produced high variance across crew members (100h–2,500h) due to out-of-distribution role profiles, while the classifier correctly assigned 3 of 4 astronauts to the "medium" category (~240h actual duration). A clear illustration of the out-of-distribution problem in applied ML.

---

### 💻 Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C8CBF?style=flat&logo=python&logoColor=white)

---

### ▶️ How to Run

```bash
pip install -r requirements.txt
python ejercicio1_descriptivo.py
python ejercicio2_inferencia.py
```

All outputs (plots, metrics, predictions) are saved to the `output/` folder.

---

### 👨‍💻 Author

Juan T. | Data Science
