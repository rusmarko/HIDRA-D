## HIDRA-D: deep-learning model for dense sea level forecasting using sparse altimetry and tide gauge data

<p align="center">
    <img src="images/logo.png" alt="HIDRA logo" width="300px">
</p>

HIDRA-D is a novel, state-of-the-art deep neural network model designed for dense sea surface height (SSH) prediction. The model leverages 
historical sea-level observations and tidal and geophysical forecasts. This repository provides the implementation 
of HIDRA-D, including code for model training and evaluation using SLA data. Pre-trained HIDRA-D weights are released, derived from training 
on data from eleven locations spanning the years 2000 to 2023. The period from June 1, 2019, to December 31, 2020, was withheld for evaluation 
purposes. Dense predictions for the test period are provided, calculated as the ensemble mean of forecasts generated from 50 atmospheric ensemble 
members. Besides pretrained weights and model outputs, the geophysical training and testing datasets, SLA measurements, and SSH measurements from Koper, Sobra, Stari Grad and Vela Luka, are publicly available at the 
locations listed below.

<p align="center">
    <img src="images/example.png" alt="example" width="700px">
</p>

### Setup

To install the required packages, run

```
pip3 install -r requirements.txt
```

### Evaluation

To evaluate the predictions of HIDRA-D on SLA data from Jun 2019 – Dec 2020, download the dense predictions and SLA data from [this link](https://doi.org/10.5281/zenodo.15790578), 
store them in the `data` folder and run

```
cd src
python3 eval.py
```

To recalculate the predictions, download the test dataset (unzip it) and pretrained HIDRA-D parameters from [this link](https://doi.org/10.5281/zenodo.15790578), store them in the `data` folder
and run

```
cd src
python3 test.py
```

Note that only tide gauge data from Koper, Sobra, Stari Grad and Vela Luka are included in the provided test dataset. However, because HIDRA-D works 
under tide gauge failures, the test script still works. To evaluate using all tide gauges, you have to manually add them (see [README.md](data%2FREADME.md)). 

### Training

Pretrained weights are available at [this link](https://doi.org/10.5281/zenodo.15790578). To retrain the model, download
the training data and normalization parameters and SLA data from the same location, store them in 
the `data` folder and run

```
cd src
python3 train.py
```

Note that only tide gauge data from Koper, Sobra, Stari Grad and Vela Luka are included in the provided train dataset. To train using all tide gauges, you have to manually add them
(see [README.md](data%2FREADME.md)).

### Structure of the Inputs

Inputs to the HIDRA-D model are geophysical, SSH and tidal data, each structured as follows:

| Name     | Shape            | Description                                                                                                                                                                                                                                                                                                                            |
|----------|------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `geophy` | 144 × 8 × 9 × 12 | Hourly geophysical forecasts from 72 h prior the prediction point to 72 h into the future. Second dimension contains mean sea-level air pressure, u10 and v10, SST, mean wave period, significant height of combined wind waves and swell, and sine and cosine of mean wave direction. Last two dimensions are latitude and longitude. |
| `ssh`    | N × 72           | Past SSH for N locations.                                                                                                                                                                                                                                                                                                              |
| `tide`   | N × 144          | Past and future tide for N locations.                                                                                                                                                                                                                                                                                                  |

Mask is denoted with `NAN` values in the ocean variables. Unknown values in tide and SSH are also denoted with `NAN` values.

The model outputs 72 dense maps representing hourly SSH forecast, exact longitudes and latitudes of the dense map can be found in `test.pth` [here](https://doi.org/10.5281/zenodo.15790578).
All inputs and outputs of HIDRA-D are standardized, the statistics are stored in `data/normalization_parameters.yaml`.

### Structure of the Data

In [README.md](data%2FREADME.md), we describe the structure of the data files used in this repository. There you can 
also find the description of how to add new locations to the dataset.

