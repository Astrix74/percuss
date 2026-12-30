# TRIPOD+AI checklist

This list shows where the paper answers each item of [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378). Section and table numbers are the same in the Chinese and English versions. Items marked "Partly" or "No" name what is missing.

| Item | Topic | Reported | Where, or what is missing |
|---|---|---|---|
| 1 | Title | Yes | Title |
| 2 | Abstract | Partly | Abstract. The study is not registered, and the abstract does not say so |
| 3a | Context and existing models | Yes | Introduction |
| 3b | Target population and intended use | Yes | Introduction |
| 3c | Known health inequalities | No | Not examined |
| 4 | Objectives | Yes | Introduction, three questions |
| 5a | Sources of data | Yes | 2.1, 2.2 |
| 5b | Dates of data collection | No | Recruitment dates are not given in this paper |
| 6a | Setting and centres | Yes | 2.1, one hospital |
| 6b | Eligibility | Yes | 2.1 |
| 6c | Treatments | Yes | 2.1, all patients were ablated successfully |
| 7 | Data preparation | Yes | 2.1, 2.3 |
| 8a | Outcome | Yes | 2.1, site of successful ablation |
| 8b | Outcome assessors | Partly | 2.1, judged by the operators. Their experience is not known to us |
| 8c | Blinding of the outcome | No | Not known to us |
| 9a | Choice of predictors | Yes | 2.3, whole waveforms of eight leads |
| 9b | Definition of predictors | Yes | 2.3 |
| 9c | Predictor assessors | Not applicable | Beats are measured by a program |
| 10 | Sample size | Yes | 2.1, the data set was fixed |
| 11 | Missing data | Yes | 2.1, 3.1 |
| 12a | Use and partition of data | Yes | 2.2, Figure 1 |
| 12b | Handling of predictors | Yes | 2.3 |
| 12c | Model type, tuning, internal validation | Yes | 2.4 to 2.7 |
| 12d | Differences between clusters | Not applicable | One hospital |
| 12e | Performance measures | Yes | 2.8 |
| 12f | Model updating | Yes | 2.4, 2.5, 2.10 |
| 12g | Calculation of predictions | Yes | 2.7, program in the repository |
| 13 | Class imbalance | Yes | No correction was used. Class frequencies enter the probabilities as they are |
| 14 | Fairness | No | Not examined, see Limitations |
| 15 | Model output and thresholds | Yes | 2.5, 2.8 |
| 16 | Development and evaluation data | Yes | 2.2, one random split of the same patients |
| 17 | Ethics | Yes | Ethics |
| 18a | Funding | No | To be stated by the author before submission |
| 18b | Conflicts of interest | No | To be stated by the author before submission |
| 18c | Protocol | Yes | Data and code. [Stage 1](../study/protocol.md), [stage 2](../docs/research/origin-network-plan.md), [simulated patients](../docs/research/patient-value-plan.md), [unit of splitting](../docs/research/split-unit-plan.md) |
| 18d | Registration | Yes | Not registered |
| 18e | Data sharing | Yes | Data and code |
| 18f | Code sharing | Partly | Data and code. The repository address is added when it is made public |
| 19 | Patient and public involvement | Yes | None |
| 20a | Flow of participants | Yes | 2.1, 2.2, 3.1 |
| 20b | Characteristics | Partly | 2.1, Table 1. Age and sex are given for the whole data set only |
| 20c | Development and evaluation compared | Partly | Table 1 compares sites, not age, sex or ECG measurements |
| 21 | Numbers in each analysis | Yes | Table 1, 2.2, 2.9 |
| 22 | Full model | Yes | Released networks in the repository |
| 23a | Performance with intervals | Partly | Table 2, Figures 3 and 4. No results by sex or age |
| 23b | Heterogeneity between clusters | Not applicable | One hospital |
| 24 | Results of updating | Yes | 3.1, 3.4 |
| 25 | Interpretation | Yes | Discussion |
| 26 | Limitations | Yes | Discussion |
| 27a | Poor or missing input | Partly | Limitations. A recording without both beat types gets no answer |
| 27b | User interaction and expertise | No | Not covered in the paper |
| 27c | Next steps | Yes | Discussion |
