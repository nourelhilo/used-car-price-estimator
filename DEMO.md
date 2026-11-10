# DriveMyCar class demo

**About 3 minutes**

1. **Research question · 25 seconds.** Can make, model, model year, and mileage beat a single median-price guess? We cleaned 99,187 scraped UK listings and kept 97,323 across nine makes.
2. **Baseline and model · 35 seconds.** The baseline guesses £14,400 for every car, which is the median asking price in the training split. We compared it with Ridge and a random forest using five-fold cross-validation. The forest had the lowest validation MAE. It averages the price estimates from 48 decision trees.
3. **Results · 45 seconds.** On 19,465 held-out listings, the forest missed by £2,409.76 on average, compared with £6,785.23 for the baseline. That is a 64.5% reduction in MAE. Point to the diagonal on the scatter plot, then show how the average miss was about £2,763 below 25,000 miles and £1,341 at 100,000 miles or above. The latter group was much smaller and may contain a different mix of cars. [Results and plots](results/results.md)
4. **One limitation · 20 seconds.** This is a historical snapshot. Prices for the same cars can shift as the UK market changes.
5. **Live prediction · 55 seconds.** Launch the app using the README. Choose **Ford → Fiesta**, enter **2017** and **40,000 miles**, leave the currency as **GBP**, and click **Estimate price**. The supplied model estimates **£8,945.77**. Change the display currency and submit again to show how the same UK estimate can be presented in a different currency.

If there is time, open **Price challenge** and invite the class to guess one asking price. Compare their miss with the model's miss to demonstrate how MAE works.
