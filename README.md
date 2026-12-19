# Ensemble-Learning-for-Predicting-Bike-Availability-Risk-in-Toronto

Predicting, one hour ahead, whether a Toronto bike-share station will be usable: available, at risk, or empty.

The problem is the last step of a ride. A rider checks the app, walks to a dock, and finds it full or empty. Most published work optimises rebalancing trucks for the operator; this project looks at the individual rider instead and turns station state into a three-class classification problem.

## Data

Two sources, joined on the hour, for July to September 2024:

- Toronto Bike Share ridership trip records, read as `Bike_Share_ridership/07-2024.csv` through `09-2024.csv`
- Environment Canada hourly weather, read as `hourly_P1H/07-2024.csv` through `09-2024.csv`

## Pipeline in `main.ipynb`

1. Load the six CSVs and concatenate ridership and weather separately.
2. Drop trips under 60 seconds so the model learns from real rides.
3. Floor start and end times to the hour.
4. Aggregate per station and hour into `Outflow` (trips starting there) and `Inflow` (trips ending there), then `Net_Flow`.
5. Classify each station-hour into the availability risk classes.
6. Shift `Net_Flow` by one hour per station to get `Previous_Hour_Flow`.
7. Merge the weather columns `Temp (°C)`, `Precip. Amount (mm)` and `Wind Spd (km/h)`.
8. Add `Hour_of_Day`, `Day_of_Week` and `Is_Weekend`, then label-encode the target.

Feature set used by the notebook:

```
Previous_Hour_Flow, Temp (°C), Precip. Amount (mm), Wind Spd (km/h),
Hour_of_Day, Day_of_Week, Is_Weekend
```

## The target classes

![The three target classes across 998,787 station-hours, and each class's share through the day](images/target-classes.png)

The notebook's three target classes across 998,787 Toronto station-hours, and how each class's share moves through the day. Drawn from the dataset the notebook itself produces - Bike Share Toronto trips for July to September 2024 from Toronto Open Data, joined with Environment Canada hourly weather for Toronto City Centre - because the notebook contains no plotting code of its own.

## State of the notebook

`main.ipynb` is the proposal plus data preparation: it builds the merged feature table and encodes the target class. The ensemble models named in the proposal (section 4) are trained and evaluated in the Kaggle notebook below, on the same pipeline, with July and August as training months and September held out. The paths in `main.ipynb` point at a mounted Google Drive folder, so it runs in Colab or with the folder placed at the same path.

`Project_proposal_group27.pdf` is the written proposal the notebook follows.

## Kaggle Notebook

The whole pipeline runs end to end on Kaggle: [Toronto Bike Share Station Availability: Hour-Ahead Risk Classification with Ensembles](https://www.kaggle.com/code/elsayedelmandoh/toronto-bike-share-station-availability-ensembles).

Weights & Biases: [toronto-bike-share-station-availability-ensembles](https://forge.coreweave.com/wandb/elsayedelmandoh7/toronto-bike-share-station-availability-ensembles) - the logged run.

---

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
