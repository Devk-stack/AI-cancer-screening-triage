-- name: tier_summary
-- Malignancy rate and model-flag rate by tumour size tier
SELECT size_tier, count(*) AS patients, sum(malignant) AS malignant,
       round(100.0*sum(malignant)/count(*),1) AS malignant_pct,
       round(100.0*sum(flagged)/count(*),1) AS flagged_pct,
       round(avg(prob),3) AS avg_risk
FROM scored GROUP BY size_tier ORDER BY min(mean_radius);

-- name: outcomes
-- Confusion matrix at the chosen threshold
SELECT sum(CASE WHEN malignant=1 AND flagged=1 THEN 1 ELSE 0 END) AS caught,
       sum(CASE WHEN malignant=1 AND flagged=0 THEN 1 ELSE 0 END) AS missed,
       sum(CASE WHEN malignant=0 AND flagged=1 THEN 1 ELSE 0 END) AS false_alarms,
       sum(CASE WHEN malignant=0 AND flagged=0 THEN 1 ELSE 0 END) AS correct_clear
FROM scored;
