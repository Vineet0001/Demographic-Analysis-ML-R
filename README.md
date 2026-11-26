# Predictive Demographic Analysis in R

Compares several machine learning models in R on the built-in `HairEyeColor` dataset: classifying eye colour from hair colour and sex, predicting how often each hair/eye/sex combination occurs, and clustering by hair colour.

## Dataset

`HairEyeColor` is a 4 × 4 × 2 contingency table (hair colour × eye colour × sex). It is converted to a data frame where each row is one combination and `Freq` is its count. The data is split 70/30 into training and test sets with `caTools::sample.split` (seed 123).

## Models

| Task | Model | Metric |
|---|---|---|
| Classify eye colour from hair + sex | Decision tree (`rpart`) | Accuracy |
| Classify eye colour from hair + sex | SVM, linear kernel (`e1071`) | Accuracy |
| Predict `Freq` from hair + eye + sex | Linear regression | RMSE |
| Predict `Freq` from hair + eye + sex | Polynomial regression (degree 2) | RMSE |
| Group by hair colour | K-means (k = 3) | Cluster centres |

The script also plots the decision tree, predicted vs actual frequency for both regressions, and the k-means clusters with `ggplot2`.

## Results

Screenshots of the plots and printed metrics from a run:

![Output 1](https://github.com/user-attachments/assets/cf69c292-e787-4616-a105-ad3b97cb88ac)

![Output 2](https://github.com/user-attachments/assets/593a5783-a082-4bdf-afdb-0e2f30903acb)

![Output 3](https://github.com/user-attachments/assets/88b07f16-8d97-4d8a-9d0e-af07d1f8f7a8)

![Output 4](https://github.com/user-attachments/assets/fb07ac90-590d-4549-87e6-01a2f11cb4fb)

![Output 5](https://github.com/user-attachments/assets/8d109acf-5d9f-4811-bfbd-599d95f664b3)

![Output 6](https://github.com/user-attachments/assets/19ffa5ef-0eb3-4047-baf2-7db36c9a227a)

![Output 7](https://github.com/user-attachments/assets/3c3513c3-7093-4f30-9e63-9e7419615304)

## Notes

Each row of the data frame is a category combination rather than an individual person, and there are only 32 rows. The classifiers therefore learn from a handful of unweighted rows, which is why their accuracy is low. Weighting rows by `Freq`, or expanding the table to one row per person, would be the next step for the classification part.

## How to Run

```r
install.packages(c("ggplot2", "caTools", "rpart", "rpart.plot", "e1071"))
source("main.R")
```

## Tech

R, ggplot2, caTools, rpart, rpart.plot, e1071
