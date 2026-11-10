# DriveMyCar

**Used-car asking price estimator · Beginner AI/ML course project**

Can four details about a used car—make, model, model year, and mileage—predict its UK asking price more accurately than guessing the training-set median for every car?

## Run the app

Install Python 3.12, then open PowerShell in this project folder. The supplied model is ready to use after installing the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Choose a make and model, enter a model year and mileage in **miles**, then click **Estimate price**. The app flags years and mileages outside the overall training ranges.

Switch to **Price challenge** for five rounds of guessing real asking prices. The actual listing price appears after you lock in your guess. At the end, your score is the average absolute miss across all five cars. When the estimator is fitted, you can compare that score with the model's. These five examples came from the original held-out split and are for the game. The full evaluation uses all 19,465 held-out listings.

The default display currency is GBP. Enter a three-letter code such as USD, EUR, or JOD to convert the UK estimate. Automatic conversion uses a dated [Frankfurter reference rate](https://frankfurter.dev/). For an offline demo or a currency without an automatic rate, enter the number of units of that currency per £1 in the manual-rate field. Currency conversion changes the display amount. The training market and evaluation currency stay UK and GBP.

## Get the data and reproduce the results

Aditya Desai published the data as a historical snapshot of scraped UK used-car listings. `price` is the asking price in British pounds (GBP), `mileage` is the odometer reading in miles, and `year` is used as the model year. Make comes from each CSV filename. [100,000 UK Used Car Data set on Kaggle](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes)

From the project folder, run these PowerShell commands.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL "https://www.kaggle.com/api/v1/datasets/download/adityadesai13/used-car-dataset-ford-and-mercedes" -o data/uk-used-cars.zip
Expand-Archive -LiteralPath data/uk-used-cars.zip -DestinationPath data/uk-used-cars -Force
.\.venv\Scripts\python.exe train.py --data data/uk-used-cars
```

You can also click **Download** on Kaggle and extract the ZIP into `data/uk-used-cars`. The nine make files should be directly inside that folder. The archive used for the included run had SHA-256 `1f1b849d2bf44d084cbc1306477cfec878d7b713dc38db93dcffbea86f9371f5`.

For your own UK listings, supply a UTF-8 CSV with the following headers. Use GBP and miles consistently throughout the file.

```csv
make,model,year,mileage,price
Ford,Fiesta,2017,40000,8000
```

The example row shows the expected format. Supply at least 20 valid, distinct listings to run the split and cross-validation.

```powershell
.\.venv\Scripts\python.exe train.py --data data/cars.csv
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python` in the commands. Download and extract the dataset from Kaggle as described above.

## What the code does

1. **Clean the listings with pandas.** Read the nine make files for Audi, BMW, Ford, Hyundai, Mercedes-Benz, Skoda, Toyota, Vauxhall, and Volkswagen. The separate Focus and C-Class files are omitted so those models enter only through their make files. Normalize letter case and spacing. Drop missing make or model, nonnumeric values, nonpositive prices, negative mileage, and years outside 1900 through next calendar year or with a fractional part. Keep zero mileage. Remove repeated rows with identical cleaned make, model, year, mileage, and asking price before splitting. The source lacks listing IDs, so this duplicate rule can also merge different cars with identical values and miss reposts with changed values.
2. **Set aside 20% for testing.** The remaining 80% goes through five-fold cross-validation. Each fold fits its own one-hot encoder and scaler on that fold’s training rows. One-hot encoding gives each make and model an indicator column and safely handles unfamiliar labels. Scaling puts year and mileage on comparable scales for Ridge. Only the four input fields go into the model. Asking price is the target.
3. **Compare three approaches.** The median baseline guesses the same training-set median for every car. Ridge fits a linear equation and penalizes large coefficients. The random forest averages predictions from 48 decision trees, which can learn patterns such as mileage having a different effect for different models.
4. **Select by validation MAE and check the held-out set.** Refit the selected pipeline and the baseline on the full training split. MAE is the average size of the miss in pounds. RMSE gives large misses more weight. R² compares squared error against predicting the test-set mean and can be negative. The app uses the exact pipeline that produced the selected model’s test results.

The cleaning rules favor listings with complete, plausible inputs. The data covers nine makes from a historical snapshot. Trim, condition, region, and market changes can affect asking prices, and the random split measures performance within this snapshot.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Load and clean listings, compare models, evaluate, and save the model and reports |
| `app.py` | Streamlit form for predictions and display currency, plus mode selection |
| `game.py` | Five-round price guessing game, answer reveals, and final score |
| `config.py` | Shared model path, input columns, and year limits |
| `requirements.txt` | Tested versions of the Python dependencies |
| `car_price_model.joblib` | Fitted preprocessing and estimator, plus training ranges and dropdown choices |
| [`results/results.md`](results/results.md) | Cleaning counts, validation scores, test results, and mileage findings |
| `results/*.png` | Predicted versus actual prices and test MAE by mileage |
| [`DEMO.md`](DEMO.md) | Short class presentation and live demo |

Use the supplied model file or one generated by your own training run. Joblib model files should come from a source you trust.
