import pandas as pd 
import numpy as np
from pandas import DataFrame
from statsmodels.tsa.stattools import adfuller, acf, pacf

class DataFeatures:
        
    # Feature Engineering -> Add lag, time_based, trend features
    @staticmethod
    def time_based_features(df):
        # df['hour'] = df['created_at'].dt.hour
        df['day_of_week'] = df['created_at'].dt.dayofweek
        df['day_of_month'] = df['created_at'].dt.day
        df['month'] = df['created_at'].dt.month
        df['quarter'] = df['created_at'].dt.quarter
        df['year'] = df['created_at'].dt.year
        return df
        
    @staticmethod
    def adf_test(series):
        result = adfuller(series.dropna())
        print('ADF Statistic:', result[0])
        print('p-value:', result[1])
        for key, value in result[4].items():
            print(f'Critical Value ({key}): {value}')
        if result[1] <= 0.05:
            print("The series is stationary.")
        else:
            print("The series is non-stationary.")

    @staticmethod
    def determine_lag_number(df: DataFrame, column: str, threshold: float = 0.1):
        """
        Determine the optimal lag number for a given column based on autocorrelation.

        Parameters:
        df (DataFrame): The input DataFrame containing the time series data.
        column (str): The column name for which to determine the lag number.
        threshold (float): The autocorrelation threshold to consider significant.

        Returns:
        int: The optimal lag number.
        """
        autocorr = df[column].autocorr()
        lag_number = 0

        for lag in range(1, 31):  # Check lags from 1 to 30
            lagged_autocorr = df[column].autocorr(lag=lag)
            if abs(lagged_autocorr) > threshold:
                lag_number = lag
            else:
                break  # Stop if autocorrelation drops below the threshold

        return lag_number
    

    @staticmethod
    def lag_features(df: DataFrame, lag: int = 5):
        """lag calculation -> if needed based on determine_lag_number function"""
        for i in range(1, lag + 1):
            df[f'buy_rate_lag_{i}'] = df['buy_rate'].shift(i)
            df[f'sell_rate_lag_{i}'] = df['sell_rate'].shift(i)
            
        return df 
            
    @staticmethod
    def technical_indicators(df: DataFrame):
        df = df.copy()
        # trend
        df["trend"] = df["sell_rate"] - df["buy_rate"]
        
        # exponential moving average
        df['buy_rate_ema7'] = df['buy_rate'].ewm(span=7, adjust=False).mean()
        df['sell_rate_ema7'] = df['sell_rate'].ewm(span=7, adjust=False).mean()

        return df
    
    @staticmethod
    def rate_of_change(df: DataFrame, periods: int = 1):
        
        df = df.copy()
        df['buy_rate_roc'] = df['buy_rate'].pct_change(periods=periods) * 100
        df['sell_rate_roc'] = df['sell_rate'].pct_change(periods=periods) * 100
        return df
    
    @staticmethod
    def volatality(df, windows=5):
        df = df.copy()
        df["volatality_buy_rate"] = df["buy_rate"].rolling(window=windows).std()
        df["volatality_sell_rate"] = df["sell_rate"].rolling(window=windows).std()
                                                             
        return df 
    
    @staticmethod
    def spread(df):
        df = df.copy()
        df["spread"] = df["sell_rate"] - df["buy_rate"]
        return df

    @staticmethod
    def feature():
        pass 