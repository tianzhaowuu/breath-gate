# Interval protocol

For the three point predictors, use patient-balanced empirical quantiles of signed tuning residuals for the initial intervals. A split-conformal alternative uses absolute calibration errors about the point forecast. For quantile predictors, record whether any adjacent levels cross before sorting. The point estimate is the rearranged median. Chronos-2 predicts independent contexts with no cross-learning and interpolates 0.025 and 0.975 between its trained levels.

For [CQR](https://arxiv.org/abs/1905.03222), the score is the larger of lower endpoint minus observation and observation minus upper endpoint. A negative correction can shrink an interval as far as its midpoint. Each of P calibration patients receives mass 1/P divided equally over their valid forecast origins, across all of their records. Take the inverse empirical CDF at coverage times (P+1)/P. Refuse a level if P is too small. This is a patient-balanced empirical procedure for dependent time series. We make no per-time or per-patient guarantee.

For [adaptive conformal inference](https://arxiv.org/abs/2106.00170) reset a state per record, horizon and coverage. On each matured observation, add gamma times (nominal miscoverage minus the observed miss indicator) to the current miscoverage level. Clip to [1/(P+1), alpha_max]. Compute the next interval with the resulting level and the unchanged calibration distribution. Feedback can arrive later than the nominal horizon when the raw target requires interpolation. Pending labels cannot change earlier decisions.

The interval score is width plus twice the distance outside the interval divided by nominal miscoverage. Patient-level coverage is averaged with equal weights. We additionally include pooled coverage, patient percentiles, the mean among the lowest ceil(P/10), interval width and score. Paired bootstrap comparisons draw patient differences with replacement.

## Retrospective proxies

Compare non-overlapping 5 s blocks to the preceding 15 s. Calculate baseline shift from the lower 5th percentile, amplitude change from the 95th to 5th percentile span, and period change from the median interpeak time. Use absolute relative changes, scaling the baseline change by the historical span. The peak detector uses a minimum separation of 1.5 s and prominence of a quarter of that span. A block without enough peaks has unknown period. A suspected hold needs a large span reduction and a remaining relative span below a training-derived upper bound for one-step motion. Thresholds use the 95th training percentiles. Groups can overlap. A regular block has four known features and no flags.

Labels are assigned at the target, exclusively for post hoc analysis. The review directory contains 50 seeded non-test recordings. Visual review remains a human task. Pressure tests inject four changes separately into a single synthetic control at 45 s for a 6 s scoring window. No inference about patients can be drawn from this check.
