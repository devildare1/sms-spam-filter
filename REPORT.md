# SMS Spam Detection

**Syed Abdul Muqeet Ayaz · Aysha Jannat Itlee**

Linear SVM with stemming achieved **98.84% accuracy** and **95.20% spam F1** on the held-out test set. It detected 119 of 128 spam messages and flagged 3 of 904 legitimate messages.

## Data and method

The UCI SMS Spam Collection contains 5,574 labeled messages, including 4,827 legitimate messages and 747 spam messages. Unicode normalization, case folding, whitespace normalization, and exact deduplication reduced the dataset to 5,159 messages, including 4,517 legitimate messages and 642 spam messages. The stratified 80/20 split yielded 4,127 training messages and 1,032 test messages. [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84)

Each model used TF-IDF word unigrams and bigrams with a minimum document frequency of two. The vocabulary and IDF were fitted inside each training fold. Five-fold stratified cross-validation compared hyperparameters and model families using spam F1, with class weighting tested where appropriate. The selected configuration was refitted on the full training split before held-out evaluation.

[Training class and length distributions](results/training-distributions.png) · [Common training terms](results/training-terms.png)

## Model comparison

Accuracy counts both classes. Precision, recall, and F1 use spam as the positive class. The majority baseline achieved 87.60% accuracy while detecting zero spam messages.

| Model | CV spam F1 | Test accuracy | Test precision | Test recall | Test spam F1 | MCC | Ham false-positive rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear SVM + stemming | 94.56% | 98.84% | 97.54% | 92.97% | 95.20% | 0.946 | 0.33% |
| Logistic Regression | 94.09% | 98.55% | 93.80% | 94.53% | 94.16% | 0.933 | 0.88% |
| Linear SVM | 94.07% | 98.55% | 93.80% | 94.53% | 94.16% | 0.933 | 0.88% |
| Multinomial Naive Bayes | 93.62% | 98.45% | 97.46% | 89.84% | 93.50% | 0.927 | 0.33% |
| Linear SVM + both | 92.65% | 98.26% | 94.35% | 91.41% | 92.86% | 0.919 | 0.77% |
| Linear SVM + stop words | 92.50% | 98.26% | 92.97% | 92.97% | 92.97% | 0.920 | 1.00% |
| Random Forest | 92.05% | 97.87% | 98.18% | 84.38% | 90.76% | 0.899 | 0.22% |
| K-Nearest Neighbors | 89.12% | 97.58% | 94.02% | 85.94% | 89.80% | 0.885 | 0.77% |
| Gradient Boosting | 84.85% | 97.09% | 97.12% | 78.91% | 87.07% | 0.860 | 0.33% |
| Decision Tree | 83.34% | 97.00% | 94.50% | 80.47% | 86.92% | 0.856 | 0.66% |
| AdaBoost | 78.00% | 95.16% | 93.33% | 65.62% | 77.06% | 0.759 | 0.66% |
| Majority baseline | 0.00% | 87.60% | 0.00% | 0.00% | 0.00% | 0.000 | 0.00% |

[Model comparison chart](results/model-comparison.png) · [Confusion matrix](results/confusion-matrix.png)

## Preprocessing and interpretation

Stemming increased linear SVM cross-validation F1 from 94.07% to 94.56%. Stop-word removal produced 92.50%, and combining it with stemming produced 92.65%. On the held-out data, the selected SVM traded two additional missed spam messages for five fewer false alarms compared with logistic regression. The confusion matrix contains 901 true negatives, 3 false positives, 9 false negatives, and 119 true positives.

The linear SVM decision score is the intercept plus each active term's TF-IDF value multiplied by its coefficient. For “Congratulations! Claim your free cash prize now.” the reconstructed score is +1.1203. The contributions from “claim,” “prize,” and “free” are approximately +0.4152, +0.3473, and +0.2924. These values express the model's scoring behavior. The notebook displays global coefficients and a complete reconstruction check for both sample messages.

## Scope and reference

These results describe one historical dataset and one stratified split. Similar messages can remain after exact deduplication. Current SMS traffic and other languages need separate evaluation.

Almeida, Gómez Hidalgo, and Silva (2013), *Towards SMS Spam Filtering: Results under a New Dataset*, IJISS 2(1), 1–18. [Paper](https://dergipark.org.tr/en/download/article-file/147938)
