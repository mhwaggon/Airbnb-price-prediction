Airbnb Price Prediction

Predicting Airbnb listing prices using machine learning and real-world marketplace data.

This project builds regression models to estimate the nightly price of Airbnb listings based on listing characteristics, location features, host attributes, and review metrics. The goal is to understand which features most strongly influence pricing and evaluate how well machine learning models can predict market prices.

The project includes full data cleaning, feature engineering, model training, and evaluation using multiple machine learning algorithms.

Business Problem

Airbnb hosts often struggle to determine the optimal nightly price for their property. Pricing too high reduces booking likelihood, while pricing too low results in lost revenue.

This project explores whether machine learning models can accurately predict Airbnb listing prices using publicly available listing data. By identifying the key drivers of pricing, hosts and analysts can better understand how factors such as location, amenities, property size, and reviews influence listing value.

Dataset

The dataset comes from Inside Airbnb, an open data project that provides publicly available Airbnb listing data for cities around the world.

Dataset includes:

Listing attributes

Host characteristics

Location information

Availability metrics

Review statistics

Amenities

Typical features include:

price

room_type

property_type

neighbourhood

accommodates

bedrooms

bathrooms

beds

number_of_reviews

review_scores_rating

host_is_superhost

availability metrics

amenities

Dataset source:

https://insideairbnb.com/get-the-data/

Each city provides a listings.csv file containing thousands of listings.

Project Workflow

The machine learning pipeline follows these steps:

Data Loading
Import Airbnb listings dataset.

Data Cleaning

Remove currency formatting from price columns

Handle missing values

Convert categorical and boolean fields

Feature Engineering

Count number of amenities

Calculate host tenure

Extract review activity duration

Transform percentage fields

Feature Selection
Select numeric and categorical predictors relevant to pricing.

Model Training
Train regression models to predict listing price.

Model Evaluation
Evaluate models using standard regression metrics.

Machine Learning Models

Two models are implemented for comparison.

Random Forest Regressor

Tree-based ensemble model that captures nonlinear relationships between features.

Advantages:

Handles mixed feature types

Captures interactions between variables

Robust to outliers

HistGradientBoosting Regressor

A gradient boosting algorithm optimized for large datasets.

Advantages:

High predictive performance

Efficient training

Handles complex nonlinear relationships

Evaluation Metrics

Model performance is evaluated using:

MAE (Mean Absolute Error)
Average absolute difference between predicted and actual price.

RMSE (Root Mean Squared Error)
Penalizes larger errors more strongly.

R² Score
Proportion of variance in price explained by the model.

Feature Importance

Feature importance is extracted from the Random Forest model to understand which listing characteristics most influence price.

Typical high-impact features include:

Location (neighborhood)

Room type

Number of bedrooms

Accommodates

Review scores

Availability

Amenities count
