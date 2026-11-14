# DriveMyCar class demo · Jordan

1. **Research question.** Can make, model, year, and mileage estimate a Jordanian asking price better than a single median guess? The February 2026 release yielded 1,153 usable ads.
2. **Baseline and model.** The baseline guesses 10,999.50 JOD for every car. Five-fold cross-validation compared that with Ridge and a random forest. Ridge had the lowest validation MAE.
3. **Results.** On 231 held-out listings, Ridge missed by 5,083.61 JOD on average, compared with 8,872.66 JOD for the baseline. The average miss was highest in the lowest mileage band. [Results and plots](results/results.md)
4. **Limitation.** Exact ad dates are unavailable. Condition, customs status, and market changes can affect asking prices.
5. **Live demo.** Choose Toyota Prius Limited, enter model year 2018 and 85,000 km, and estimate its price. Open **Listings** to filter the comparison table or visit a marketplace. If time allows, invite the class to play one round of **Price Challenge**.
