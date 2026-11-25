# Exploratory analysis

8,067 cleaned used-car listings from 2024 (after removing down-payment ads).

## Prices

Median ask **10,500 JOD**; 80% of cars list between 2,700 and 26,500 JOD. The long right tail is why the models predict log price.

![Price distribution](eda_price_distribution.png)

## Depreciation

Across all cars aged 1–20 years, each extra year of age goes with roughly **8% lower** asking prices (simple log-linear fit, before accounting for make and model).

![Depreciation](eda_depreciation.png)

## Fuel type

| Fuel | Listings | Median ask (JOD) | Median model year |
|---|---:|---:|---:|
| Gasoline | 4,052 | 6,300 | 2010 |
| Diesel | 414 | 9,500 | 2013 |
| Hybrid | 1,751 | 12,500 | 2017 |
| Electric | 1,464 | 15,900 | 2022 |
| Plug-in - Hybrid | 241 | 28,900 | 2020 |
| Mild Hybrid | 143 | 38,500 | 2021 |

Electric and plug-in cars are much newer on average, so part of their higher price is just age. The model separates the two effects.

![Fuel](eda_fuel.png)

## Condition and paperwork

| Body condition | Listings | Median ask (JOD) | Median model year |
|---|---:|---:|---:|
| Excellent | 4,817 | 12,500 | 2018 |
| Good | 1,316 | 6,500 | 2011 |
| Fair | 187 | 6,500 | 2012 |
| Poor | 110 | 8,500 | 2013 |

| Customs | Listings | Median ask (JOD) | Median model year |
|---|---:|---:|---:|
| With Customs | 7,840 | 10,400 | 2015 |
| Without Customs | 225 | 16,800 | 2021 |

Raw medians mislead here: condition and customs status go together with age and car type, so these tables do not show the effect of the field on its own. The model's feature importance (see REPORT.md) does, and finds these fields matter far less than make, model and year.

## Most-listed makes

| Make | Listings |
|---|---:|
| Hyundai | 1,220 |
| Kia | 950 |
| Toyota | 936 |
| Mercedes Benz | 573 |
| Volkswagen | 397 |
| Ford | 381 |
| Mitsubishi | 359 |
| Honda | 276 |
| BMW | 262 |
| Nissan | 256 |
