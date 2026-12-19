# Novartis Breast Cancer Progression Prediction

Kaggle competition work by Jashwanth Dasari.

- Competition: https://www.kaggle.com/competitions/novartis-breastcancer
- Task: rank relative risk of earlier disease worsening from early clinical records
- Metric: domain-stratified Harrell C-index, averaged across STUDYTYPE 1 and 2
- Deadline: March 18, 2027, 11:59 PM UTC
- Prize pool: $50,000

## Build Progress

- Day 1, Dec 17, 2026: joined, reviewed rules/data. Train 1,146 rows, all STUDYTYPE 2; test mixes STUDYTYPE 1 and 2. Built longitudinal aggregates (VS, ECOG, EG, QS1, QS2, prior meds/radiation/surgery), 388 features. HGB OOF C-index 0.5968, ExtraTrees 0.6123, ensemble 0.6105. Notebook: https://www.kaggle.com/code/dsrijshwnth/novartis-breast-cancer-jashwanth-v1 submitted Dec 17, 2026: public score 0.69, rank 53, 1/3 daily submissions used.
- Dec 17, 2026 (later): best public score improved to 0.70 (v2/v7/v8), rank 138 that night; top 10 sat at 0.71. Best OOF Cox blend was 0.6431 on a single split (seed-averaged about 0.638), but OOF gains were not translating to the public leaderboard. Next step: clean final notebook and study the STUDYTYPE domain shift instead of more blending.

## Structure

- `src/` training and feature code
- `notebooks/` Kaggle notebook code
- `submissions/` generated submission files
- `data/` local competition data, not committed

## Notes

Higher prediction means higher risk of earlier progression. Code competition: final submission must run in a Kaggle Notebook and produce `submission.csv` with `USUBJID,prediction`.
- Validation note: track OOF C-index separately by STUDYTYPE, since train is all STUDYTYPE 2 while test mixes STUDYTYPE 1 and 2; a blended score alone can hide domain shift.

