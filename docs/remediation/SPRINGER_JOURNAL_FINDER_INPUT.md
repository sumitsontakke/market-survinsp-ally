# Springer Journal And Funding Finder Input

Generated: 2026-08-10

Use this with Springer Nature's Journal and funding finder:
https://link.springer.com/journals

Institution to test for funding:

```text
PES University
```

If the finder does not recognize the institution, also test:

```text
PES University, Bengaluru, India
PES University, Bangalore, India
```

## Recommended Input: Applied Surveillance Pipeline Framing

This is the stronger input for Digital Finance, Financial Innovation,
Applied Intelligence, SN Computer Science, and other applied-AI venues.

### Title

```text
Trade Market Manipulation Detection with Graph Neural Networks: A Calibrated-Synthesis-to-Deployment Surveillance Pipeline
```

### Abstract

```text
We describe an end-to-end surveillance pipeline for detecting collusive
trade-market manipulation that ties together five components: a daily
NSE bhavcopy calibration loop, a Cont-2001-stylised synthetic market
generator, an agent-based simulator (ABIDES) used as a second substrate
to test generator shift, a graph neural network detector with an
optional second-stage classifier, and a Streamlit investigation
dashboard that surfaces flagged traders with per-feature evidence and a
language-model justification card. We argue that the pipeline is the
contribution: each layer was driven by a specific surveillance
requirement, including investigator interpretability, robustness across
parameter shifts, and controllable false-positive cost. We instantiate
the detector layer with three architectures: a two-feature GraphSAGE
baseline, a gradient-boosted bolt-on classifier consuming the GraphSAGE
trader score plus six engineered features, and a feature-augmented
GraphSAGE model that ingests the same six features as node attributes.
We report results across within-generator, cross-generator, and
leave-one-family-out regimes. The augmented network lifts within-OOD
edge AUC from 0.638 to 0.984; the bolt-on classifier reaches pooled
trader AUC 0.968; the augmented network retains AUC 0.842 across a
different simulator while the baseline collapses to chance. A final
pre-registered 50-run benign Phase-G cohort evaluates benign-only
false-positive rates across threshold policies. We discuss the practical
implication: per-generator threshold calibration, investigator-facing
evidence, and an interpretable feature representation are at least as
important as model complexity.
```

### Keywords

```text
Market surveillance; collusive trading detection; graph neural networks;
financial fraud detection; calibrated synthetic data; agent-based
simulation; ABIDES; RegTech; operating-point selection; false-positive
rate; out-of-distribution evaluation; investigator dashboard.
```

## Alternative Input: Machine-Learning / OOD Framing

Use this if targeting Machine Learning, Data Mining and Knowledge
Discovery, or a stronger ML-methodology venue.

### Title

```text
Feature-Augmented Graph Neural Networks for Out-of-Distribution Detection of Collusive Market Manipulation: A Multi-Cohort Study
```

### Abstract

```text
Surveillance systems that flag collusive trading must hold up when the
parameters, seeds, and even the data-generating process shift. We report
a multi-stage study of a two-layer GraphSAGE manipulation detector
augmented with six taxonomy-grounded per-trader features, evaluated
across three increasingly difficult generalisation regimes: a
parameter-disjoint synthetic OOD cohort, a cross-generator cohort whose
manipulators are produced by ABIDES, and a leave-one-family-out setting
that withholds one manipulation family during training. On a fifty-run
out-of-distribution cohort with parameter-disjoint manipulation
scenarios, the feature-augmented model lifts edge-level ROC AUC from
0.638 to 0.984 and trader recall from 43 percent to 83 percent at 74
percent purity. The same features, fed into a gradient-boosted
second-stage classifier on top of the baseline graph network, reach
pooled trader AUC 0.968 under leave-one-run-out cross-validation and
clear the 99-percent precision bar at 62-percent recall. On a fifteen-run
cross-generator cohort, the augmented network retains edge AUC 0.842
while the two-feature baseline collapses to chance. A pre-submission
audit and remediation pass adds statistical confidence intervals,
family-disjoint control diagnostics, and a final pre-registered benign
false-positive-rate cohort. We discuss the implications for robust
surveillance systems and cross-distribution operating-point calibration.
```

### Keywords

```text
Graph neural networks; GraphSAGE; out-of-distribution generalisation;
dataset shift; financial fraud detection; market manipulation;
agent-based simulation; feature augmentation; false-positive-rate
calibration; reproducible machine learning.
```
