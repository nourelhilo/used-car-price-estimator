# DriveMyCar class demo · Jordan

1. **Research question.** Can make, model, year, and mileage estimate a Jordanian asking price better than a single median guess? The cleaned snapshot has 8,144 listings from 14 cities.
2. **Baseline and model.** The baseline guesses 10,100 JOD for every car. Five-fold cross-validation compared that with Ridge and a random forest. The forest had the lowest validation MAE.
3. **Results.** On 1,629 held-out listings, the model missed by 4,098.80 JOD on average, compared with 7,953.84 JOD for the baseline. The average miss was highest in the lowest mileage band. [Results and plots](results/results.md)
4. **Limitation.** The ads were collected in 2024. Trim, condition, customs status, and market changes can all affect the asking price.
5. **Live demo.** Choose Toyota Prius, enter model year 2014 and 115,000 km, and estimate its price. Open **Listings** to filter comparable historical ads by city. If time allows, invite the class to play one round of **Price Challenge**.
