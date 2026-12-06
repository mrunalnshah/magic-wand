# Classifier Family - Support Vector Machine

> **Version** 1 | **Updated** 2026-12-05 | **Draft**

## 1. Overview

This document describes the support vector machine (SVM) classifier family,
short name `svm`. It covers the model, its hyperparameters with their kinds,
defaults and ranges, how a model is trained, what it learns from the data it
is given, the metrics it adds, how a trained model is saved and how the shared
library loads it and predicts with it, the experiment definitions of the
family, the cost of an exploration, the decisions behind the design and the
tests. After reading it you will be able to write the tasks for the family and
to explore and train it.

The family follows the training design (`training/docs/design.md`, sections 6
to 8) and the classifier design of the shared library (`lib/docs/design.md`,
section 13). This document states only what is specific to the SVM.

## 2. Model

A support vector machine separates two labels with the boundary that leaves
the widest margin between them. A kernel lets the boundary curve: the model
compares a gesture with stored training gestures, the **support vectors**,
through a kernel function, and adds the comparisons with learned weights, the
**dual coefficients**. The family offers two kernels:

- **RBF** (radial basis function): the kernel value of two gestures is
  exp(-gamma times the squared distance between them). It gives a curved
  boundary; gamma sets how far the influence of one support vector reaches.
- **Linear**: the kernel value is the dot product of the two gestures. It
  gives a flat boundary.

The penalty **C** sets the trade-off between a wide margin and training
gestures on the wrong side of it.

**Multiclass.** The SVM separates two labels at a time. With k labels the
model holds k(k-1)/2 **pairwise** classifiers, one for each pair of labels
(one-vs-one). Each gives a **decision value** for its pair: the sum of the
kernel values between the gesture and the support vectors of the two labels,
weighted by their dual coefficients, plus the pair's **intercept**. A positive
value favors the first label of the pair. The support vectors are shared by
all pairs that involve their label.

**Probabilities.** The confidence of a classifier is a probability (training
design, section 6), and a decision value is not one. Each pairwise decision
value is turned into a pairwise probability with a sigmoid fitted for that
pair (**Platt scaling**): the probability that the first label wins is
1 / (1 + exp(A times the decision value plus B)), with A and B learned per
pair. The pairwise probabilities are combined into one probability per label
by **pairwise coupling**, the second method of Wu, Lin and Weng (2004), as
libsvm implements it. The predicted spell is the label with the highest
probability, and the confidence is that probability.

**Features.** The model reads the normalized gesture of 190 numbers. The
numbers have different units and spreads: a step's displacement is a small
fraction of the frame height, and the duration is in seconds. Every feature is
therefore standardized before it reaches the kernel: its mean is subtracted
and the result divided by its standard deviation.

The training dependency is scikit-learn, whose SVM is libsvm. Inference
needs only numpy (section 7).

## 3. Hyperparameters

Hyperparameter names are snake case in Python and camel case in experiment
definitions and in saved classifiers.

| Python | Definition | Kind | Default | Range |
|---|---|---|---|---|
| `kernel` | `kernel` | choice | `rbf` | `rbf`, `linear` |
| `c` | `c` | float | 1.0 | 0.0001 to 10000 |
| `gamma_scale` | `gammaScale` | float | 1.0 | 0.0001 to 1000 |
| `class_weight` | `classWeight` | choice | `none` | `none`, `balanced` |
| `tolerance` | `tolerance` | float | 0.001 | 0.000001 to 0.1 |

Ranges include their ends.

- **`kernel`**: the kernel of section 2.
- **`c`**: the penalty C. Small values give a wide, soft margin; large values
  fit the training gestures more closely.
- **`gamma_scale`**: the RBF gamma as a multiple of 1 divided by the number of
  features. The model uses gamma = `gamma_scale` / 190. Standardized features
  have a variance of 1, so 1.0 is the usual starting value, 1 / (features
  times variance). The linear kernel ignores it.
- **`class_weight`**: `none` weights every gesture equally. `balanced`
  multiplies C for each label by the number of training gestures divided by
  (k times the number of training gestures of that label), so a rare label
  counts as much as a common one.
- **`tolerance`**: the solver stops when no training gesture violates the
  optimality conditions by more than this amount.

Fixed settings, not hyperparameters:

| Setting | Value |
|---|---|
| Feature scaling | Standardize every feature (section 5) |
| Multiclass | One-vs-one |
| Probability folds | 5, internal to the training set |
| Solver iteration cap | 1,000,000 per pairwise classifier |
| Kernel cache | 500 MB |

## 4. Training

The SVM trainer is a subclass of the common trainer (training design, section
6). The common trainer validates the hyperparameters, splits nothing, times
the training, computes the standard metrics and writes the classifier
description. The SVM trainer adds fitting, prediction, the model files and its
own metrics.

```text
 training set                         evaluation set
      |                                     |
      v                                     |
 +----------+  mean, scale  +----------+    |
 | Scaling  |-------------->|  Solver  |    |
 | (fit)    |  standardized | (libsvm) |    |
 +----------+  gestures     +----+-----+    |
                                 |          |
              support vectors, dual         |
              coefficients, intercepts,     |
              pairwise A and B              |
                                 v          v
                         +---------------------+
                         | Library classifier  |--> probabilities
                         | (built from arrays) |    --> metrics
                         +---------------------+
```

1. **Validate.** The common trainer checks the hyperparameters against the
   table of section 3 and fills in defaults.
2. **Scale.** The trainer computes the mean and the standard deviation of
   every feature over the training set and standardizes the training
   gestures. A feature with a standard deviation of 0 is given a scale of 1.
3. **Fit.** The solver fits the one-vs-one SVM to the standardized training
   gestures with the kernel, C, gamma, class weights and tolerance of the
   hyperparameters, and the probability calibration switched on. The
   calibration fits the pairwise sigmoids on an internal 5-fold split of the
   same training set. The seed of the run seeds that split.
4. **Extract.** The trainer takes the fitted arrays from the solver: the
   support vectors (in standardized units), the dual coefficients, the
   intercepts, the number of support vectors of each label and the pairwise A
   and B. With the mean, the scale, the kernel and gamma they are the whole
   model.
5. **Build the library classifier.** The trainer builds the library's SVM
   classifier from those arrays, in memory.
6. **Predict.** Every probability the trainer reports, for the metrics, for
   the predictions of the evaluation set and for the timing, comes from the
   library classifier. The metrics therefore describe what inference
   computes.
7. **Save**, when asked: the trainer writes the arrays in the form of section
   7, and the common trainer writes the classifier description.

The label order is the sorted list of the labels in the training set, as the
common trainer sets it. The solver orders its labels the same way, and every
array follows that order.

## 5. Learning from data

Everything the model learns comes from the training set the trainer is given.
The evaluation set is used only to compute the metrics.

| Learned | From |
|---|---|
| Feature mean and scale | The training set |
| Support vectors, dual coefficients, intercepts | The training set |
| Pairwise sigmoids (A, B) | Internal 5-fold split of the training set |
| Class weights, when `balanced` | Label counts of the training set |

Gamma is not learned: it is `gamma_scale` divided by the fixed number of
features.

**Stopping.** The SVM has no early stopping and looks at no validation data.
The solver stops when the optimality conditions hold within `tolerance`, or
at the iteration cap. A run that reaches the cap is reported through the
`converged` metric (section 6) instead of failing, so an exploration finishes
and shows which hyperparameter candidates did not converge.

All of these are saved with the model, and the library applies them
unchanged.

## 6. Metrics

The trainer reports the standard metrics of the training design (section 6)
and three of its own. Metric names are snake case.

| Metric | Meaning |
|---|---|
| `support_vectors` | Number of distinct support vectors |
| `support_vector_share` | Support vectors divided by training gestures |
| `converged` | 1 if every pairwise classifier stopped before the cap, else 0 |

The number of support vectors sets the size of the saved model and the time
to classify a gesture. A share near 1 shows that the model keeps most of the
training set and is likely to overfit or to have too small a C. The explorer
averages metrics over folds, so the mean of `converged` is the share of
folds that converged.

## 7. Saved model and inference

### 7.1 Saved form

A saved SVM classifier is a folder with the classifier description that every
family has (library design, section 13), with family `svm`, and two files of
the family's own:

- **Model description**, JSON with camel case keys:

  | Key | Meaning |
  |---|---|
  | `formatVersion` | Version of the SVM model form, 1 |
  | `kernel` | `rbf` or `linear` |
  | `gamma` | The gamma the model uses (gammaScale / 190) |

- **Model arrays**, a compressed numpy archive of plain numeric arrays, in
  64-bit floats except the counts. With k labels, p = k(k-1)/2 pairs, n
  support vectors and 190 features:

  | Array | Shape | Meaning |
  |---|---|---|
  | `featureMean` | 190 | Mean of each feature |
  | `featureScale` | 190 | Standard deviation of each feature, or 1 |
  | `supportVectors` | n x 190 | Support vectors, standardized |
  | `supportCounts` | k | Support vectors of each label (integers) |
  | `dualCoefficients` | (k-1) x n | Dual coefficients, libsvm layout |
  | `intercepts` | p | Intercept of each pair |
  | `pairwiseA` | p | Sigmoid A of each pair |
  | `pairwiseB` | p | Sigmoid B of each pair |

  Support vectors are grouped by label in label order. Pairs are ordered
  (0, 1), (0, 2), ..., (0, k-1), (1, 2), ..., (k-2, k-1) by label index.

The archive holds numbers only, no pickled objects, so loading it runs no
code from the file.

### 7.2 Loading and prediction in the library

The library implements the SVM classifier with numpy alone. It registers the
family `svm` with the classifier registry when the library's classifiers are
imported, so a saved SVM loads like any other classifier.

**Loading** reads the classifier description (the common checks of the
library design apply), then the model description and the arrays. It rejects,
with an invalid classifier file error that names the problem:

- a model form version other than 1, or an unknown kernel;
- a missing array, or an array whose shape does not match k (from the label
  list), p, n and 190 as in section 7.1;
- support counts that do not add up to n.

**Prediction** of a batch of normalized gestures:

1. Standardize every gesture with `featureMean` and `featureScale`.
2. Compute the kernel between every gesture and every support vector.
3. Compute the decision value of every pair from the kernel values, the dual
   coefficients of the pair's two labels and the pair's intercept.
4. Turn each decision value into a pairwise probability with the pair's
   sigmoid, limited to the range 1e-7 to 1 - 1e-7.
5. Combine the pairwise probabilities of each gesture into one probability
   per label by pairwise coupling, as libsvm does: at most max(100, k)
   iterations, stopping when the largest change is below 0.005 / k.

The result has one row per gesture and one column per label, in the label
order of the classifier description. A batch gives the same result as its
gestures one at a time. For the same arrays, the library's probabilities
equal those of scikit-learn within 1e-6.

An SVM needs at least two labels. The trainer rejects a training set with
one label with an error that says so.

## 8. Experiment definitions

The family has two definitions, in the experiments folder of the family. Both
rank hyperparameter candidates with the comparator `byMetric`, metric
`log_loss`, direction `min`. Hyperparameters that a definition does not list
take their defaults.

**`svm-coarse`** locates the region of good values on a wide grid.

| Setting | Value |
|---|---|
| Validation | `kFold`, 3 folds |
| `kernel` | `rbf` |
| `c` | log range 0.1 to 100, 4 values |
| `gammaScale` | log range 0.1 to 10, 4 values |
| Candidates | 16 |

**`svm-fine`** refines around the best coarse candidate.

| Setting | Value |
|---|---|
| Validation | `kFold`, 5 folds |
| `kernel` | `rbf` |
| `c` | log range, best / 3.16 to best x 3.16, 3 values |
| `gammaScale` | log range, best / 2.15 to best x 2.15, 3 values |
| Candidates | 9 |

The committed fine definition is centered on the defaults (`c` 0.316 to 3.16,
`gammaScale` 0.464 to 2.15). Before a fine run, the user moves both ranges to
center on the best coarse candidate and commits the change; the run keeps a
copy of the definition it used. Its ranges reach halfway to the neighboring
coarse values, so the fine grid covers the gaps the coarse grid left.

## 9. Cost of an exploration

The estimate assumes the current data: about 7,100 accepted gestures, 7
labels, so a training set of about 5,700 gestures.

| Quantity | Coarse | Fine |
|---|---|---|
| Gestures trained on per fold | about 3,800 | about 4,550 |
| Fits | 16 x 3 = 48 | 9 x 5 = 45 |
| Time per fit (estimate) | 5 to 15 s | 6 to 18 s |
| Exploration (estimate) | 4 to 12 min | 5 to 14 min |

A fit solves 21 pairwise problems of about 1,100 to 1,300 gestures each, and
the probability calibration repeats the fit on 5 internal folds, so a fit
costs about six plain fits. Large C converges slowest.
Training the final model is one fit on the whole training set.

Classifying one gesture computes the kernel against at most n support
vectors of 190 numbers, well under a millisecond for a few thousand support
vectors. A saved model with 3,000 support vectors takes about 4.6 MB.

The measured times of the first real exploration are recorded in task TR-V2.

## 10. Decisions

| Decision | Reason |
|---|---|
| RBF and linear kernels only | Polynomial adds two settings, rarely wins |
| `gamma_scale` instead of gamma | One kind (float); 1.0 is the usual start |
| Always standardize features | RBF distances need equal units |
| One-vs-one | The native multiclass of libsvm |
| Platt scaling and coupling | Calibrated probabilities from libsvm itself |
| Confidence from probabilities | Training design: confidence is a probability |
| Predict through the library | Metrics describe what inference computes |
| Plain arrays, numpy archive | Inference needs no scikit-learn, no pickle |
| 64-bit floats | Library and scikit-learn agree to 1e-6 |
| Iteration cap, `converged` | A slow candidate cannot stall a run |
| Coarse with 3 folds | Halves its cost; it only locates the region |
| Rank by `log_loss` | The threshold relies on calibrated confidence |
| `classWeight` not searched | The labels are balanced within 15% |

## 11. Tests

All tests use small synthetic data and finish in seconds.

**Library classifier** (numpy only):

- A hand-built model with two or three labels and a few support vectors gives
  the probabilities computed by hand, for both kernels.
- Probabilities have the right shape, sum to 1, and a batch equals its
  gestures one at a time.
- Loading rejects a wrong model form version, an unknown kernel, a missing
  array, a wrong shape and support counts that do not add up.
- A saved SVM loads through the registry once the library's classifiers are
  imported.
- Loading and prediction work while scikit-learn cannot be imported.

**Trainer**:

- Validation fills in the defaults and rejects an unknown name, a wrong kind
  and a value out of range, naming the hyperparameter.
- On well separated synthetic labels the trainer reaches high accuracy, for
  both kernels.
- The library classifier built from the fitted arrays gives the same
  probabilities as scikit-learn within 1e-6.
- The feature mean and scale equal those of the training set, and shifting
  the evaluation set does not change them.
- The same seed gives the same metrics and the same arrays.
- The reported metrics include the three of section 6, and `converged` is 0
  when the test lowers the iteration cap.
- A saved model loads in the library and gives the same probabilities as the
  trainer did.

**Experiment definitions**:

- Every definition of the family loads, and every hyperparameter candidate
  passes the trainer's validation.
- A reduced version of each definition runs through exploration and final
  training on a synthetic dataset.

## 12. Requirement coverage

| Requirement | Section |
|---|---|
| R3.1 to R3.3 (train, metrics, predictions) | 4, 6 |
| R3.4 (hyperparameters, defaults, validation) | 3 |
| R3.5 (saved for the library) | 7 |
| R3.6 (learning from the training set) | 5 |
| R3.7 (family added with trainer and definition) | 4, 8 |
| N1 (reproducible) | 4 |
| N4 (practical speed) | 9 |
| N6 (light inference) | 7 |
