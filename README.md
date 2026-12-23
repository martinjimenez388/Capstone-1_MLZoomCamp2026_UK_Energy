# Capstone-1_MLZoomCamp2026_UK_Energy
Repository created for the capstone project 1 of the Machine Learning ZoomCamp 2026.

## Problem description
Accurately estimating ongoing electricity consumption is crucial for maintaining the proper functioning of large-scale power supply systems. System overloads, energy consumption peaks and signal instabilities can result in significant losses for stores and other businesses due to energy cut-offs, as well as affecting equipment integrity in some households. Therefore, the ability to predict these events enables energy providers to prepare for and address these issues, ensuring the supply system continues to function properly or allowing them to fix any problems as soon as possible.

## Getting the data
For this project, we use data available in the official National Energy System Operator webpage. They can be found here: [NESO_ENERGY](https://www.neso.energy/data-portal/historic-demand-data?custom_action=/data-portal/historic-demand-data&order=metadata_modified&sort=desc&page=0) and weather data in [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api?hourly=temperature_2m,relative_humidity_2m&bounding_box=52.27,13.16,52.77,13.66&start_date=2016-01-01&end_date=2026-11-25#hourly_weather_variables). However, data used for this project is directly prodived in the **demanddata_uk.zip** compressed file, in the /data subdirectory. Just extract its files into the same folder for the notebooks and scripts to properly load the data.

## Using the notebook
uv run --with jupyter jupyter lab