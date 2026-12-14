# Picking the best of many models: how much does luck fool us?

## The idea in one example

Give 100 students a test with only 10 questions and pick the one with the highest grade. That student is probably good, but also lucky. On a new test, their grade will likely drop.

AI agents that write machine learning code do the same thing. They try many programs, score each one on a small validation set, and keep the best. The more programs they try, the more likely the winner just got lucky, and the more its score overstates how good it really is.

This script measures that effect. It uses random scikit-learn models in place of the programs an agent would write. It is a small simulation, not a test of a real agent.

## What the script does

For each dataset, 30 times with a different random split:

1. Train 100 random models (logistic regression, random forest, extra trees, gradient boosting) on 2,000 rows.
2. Score each model on a small validation set of 100, 300 or 1,000 rows.
3. Pick the model with the best validation score, after trying 1, 5, 10, 25, 50 or 100 models.
4. Score the picked model on a large test set (over 40,000 rows). This is close to its real quality.
5. Compare the two scores. The difference is how much luck inflated the choice.

The test set is never used to pick a model, only to check the pick afterwards.

It also tries one fix: before picking, mix each model's score with the scores of the models most similar to it, so that one lucky score counts less. "Similar" is measured in two ways: by the model's settings, or by how the two models rank the validation rows.

Datasets, from OpenML: adult (1590), bank-marketing (1461), electricity (151). Scores are AUC, where 1 is perfect and 0.5 is guessing.

## Results

**1. A small validation set fools the choice, and more so the more models you try.** With 100 validation rows, the picked model's validation score was higher than its real score by:

| dataset | after 5 models | after 100 models |
|---|---|---|
| adult | 0.008 | 0.019 |
| bank-marketing | 0.021 | 0.036 |
| electricity | 0.015 | 0.027 |

With 1,000 validation rows the gap stayed at about 0.01 or less. With just 1 model there is no choice, and the gap was close to zero, as it should be.

**2. With a small validation set, trying more models stops paying off early.** With 100 validation rows, the real score of the picked model stopped improving after about 25 models (adult 0.900 at 25 and 0.898 at 100). With 1,000 rows it kept improving up to 100 models (adult 0.899 to 0.905, electricity 0.889 to 0.902). After 100 models, picking on 1,000 rows gave a model about 0.008 better than picking on 100 rows, on all three datasets.

**3. Mixing scores with similar models did not help.** Compared split by split, it was never clearly better than the plain choice, and mixing by settings was clearly worse with 1,000 rows and 100 models (about 0.003 lower on adult and bank-marketing). A likely reason: all models are scored on the same validation rows, so they share the same luck, and averaging them does not remove it.

## Files

* `run_experiment.py`: the whole experiment.
* `results/results.csv`: one row per split, validation size, number of models and picking rule.
* `results/summary.csv`: averages with standard errors. `optimism` is validation score minus real score. `regret` is how far the picked model is from the best one tried.
* `results/paired_vs_raw.csv`: how much the mixing rules gained or lost against the plain choice.
* `results/optimism.png`: the gap from result 1, for each dataset.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas "scikit-learn>=1.10" matplotlib
python run_experiment.py --smoke-test
python run_experiment.py
```

The first run downloads the datasets. The smoke test is a one minute check on fake data.

## Limits

* Random models are not an agent. A real agent picks its next program based on earlier scores.
* Similar settings are not the same as similar code.
* bank-marketing has few positive rows (about 11 in a 100 row validation set), which explains part of its larger gap.
* electricity is a time series and the splits are random, so nearby time points end up in both training and test. This raises every score but affects all models alike.
