import os

import boto3
import pandas as pd
import yaml

from src.logger.logger import logger

with open("params.yaml") as f:
    params = yaml.safe_load(f)["make_dataset"]

# Download the raw dataset from the S3 bucket
raw_path = "data/raw/2015_Green_Taxi_Trip_Data.csv"
os.makedirs(os.path.dirname(raw_path), exist_ok=True)

s3 = boto3.client("s3", region_name=params["S3_REGION"])
s3.download_file(params["S3_BUCKET"], params["S3_KEY"], raw_path)
logger.info(f"Downloaded raw data from S3 to {raw_path}")

# low_memory=False makes pandas read the whole file at once, to avoid 'DtypeWarning'
df = pd.read_csv(raw_path, low_memory=False)
logger.info(f"Raw shape: {df.shape}")

# Some number columns arrive as text. Unreadable values become NaN and are removed by the filters below.
for column in params["TEXT_TO_NUMBER_COLUMNS"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Ehail_fee is 100% empty, so it is dropped
df = df.drop(columns=params["DROP_COLUMNS"], errors="ignore")

# Remove rows that are exact copies of another row
df = df.drop_duplicates()
logger.info(f"After removing duplicates: {len(df)}")

# Keep only valid vendor codes. A NaN vendorid is removed here too.
df = df[df["vendorid"].isin(params["VALID_VENDOR_IDS"])]
logger.info(f"After vendorid filter: {len(df)}")

# Fares from MIN_FARE to MAX_FARE (removes negative fares and errors like $2,084)
df = df[df["Fare_amount"].between(params["MIN_FARE"], params["MAX_FARE"])]
logger.info(f"After Fare_amount filter: {len(df)}")

# Trips from MIN_DISTANCE to MAX_DISTANCE miles (a 0-mile trip has no real distance)
df = df[df["Trip_distance"].between(params["MIN_DISTANCE"], params["MAX_DISTANCE"])]
logger.info(f"After Trip_distance filter: {len(df)}")

# 1 to 6 passengers
df = df[df["Passenger_count"].between(params["MIN_PASSENGERS"], params["MAX_PASSENGERS"])]
logger.info(f"After Passenger_count filter: {len(df)}")

# Valid rate codes are 1 to 6, code 99 means unknown
df = df[df["rate_code"].between(params["MIN_RATE_CODE"], params["MAX_RATE_CODE"])]
logger.info(f"After rate_code filter: {len(df)}")

# Pickup and dropoff must be inside the NYC area (this removes the (0, 0) points in the ocean)
df = df[
    df["Pickup_latitude"].between(params["MIN_LATITUDE"], params["MAX_LATITUDE"])
    & df["Dropoff_latitude"].between(params["MIN_LATITUDE"], params["MAX_LATITUDE"])
]
logger.info(f"After latitude filter: {len(df)}")

df = df[
    df["Pickup_longitude"].between(params["MIN_LONGITUDE"], params["MAX_LONGITUDE"])
    & df["Dropoff_longitude"].between(params["MIN_LONGITUDE"], params["MAX_LONGITUDE"])
]
logger.info(f"After longitude filter: {len(df)}")

# NOTE: the date features, the 50,000-row sample and the train/test split are NOT done here.
# They live in build_features.py, so cleaning stays separate from feature engineering.

clean_path = "data/interim/cleaned_data.csv"
os.makedirs(os.path.dirname(clean_path), exist_ok=True)
df.to_csv(clean_path, index=False)

logger.info(f"Cleaned data saved, shape={df.shape}")
