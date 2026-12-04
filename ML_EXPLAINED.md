# The machine-learning part, in plain English

## The problem
Each of 569 breast-mass samples has 30 measurements (size, texture, shape) from a digitised biopsy image. We predict: **malignant or benign?**

## Two models, one simple and one advanced
- **Logistic regression**: weighs each measurement and outputs a probability. Simple, explainable, a strong baseline.
- **Gradient boosting**: builds many small decision trees, each correcting the last. More flexible, harder to explain.
We compare them fairly rather than assuming the fancier one wins.

## How we test honestly
**5-fold cross-validation:** split patients into 5 groups; train on 4, predict the 5th, rotate. Every prediction comes from a model that never saw that patient. Metric: **AUC** (1.0 = perfect ranking, 0.5 = coin flip).

## The business twist: choosing the threshold by cost
A probability is not a decision. Missing a cancer is far worse than a false alarm. We assume (illustrative) a missed cancer costs 50x a false alarm and pick the threshold with the lowest total cost, instead of the default 0.5.

## Interview Q&A
**Why not just maximise accuracy?** Accuracy treats both errors equally; clinically they are not.
**Sensitivity vs specificity?** Sensitivity = share of cancers caught. Specificity = share of healthy cleared.
**Why cross-validation?** Scoring on training data flatters the model.
**Limits?** 569 samples from one dataset; real deployment needs external validation, bias checks and clinician oversight. The 50:1 cost ratio is an assumption, not a clinical fact.
