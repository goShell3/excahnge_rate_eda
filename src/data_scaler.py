import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pandas import DataFrame

class DataScaler:
    def __init__(self, look_back_steps: int = 60):
        self.look_back_steps = look_back_steps
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

    def _create_sequences(self, X, y):
        X_seq, Y_seq = [], []
        for i in range(len(X) - self.look_back_steps):
            X_seq.append(X[i:(i + self.look_back_steps)])
            Y_seq.append(y[i + self.look_back_steps])
        return np.array(X_seq), np.array(Y_seq)

    def preprocessing(self, df: DataFrame, target_cols=['buy_rate', 'sell_rate']):
        # Split
        split_point = int(len(df) * 0.75)
        features = df.drop(columns=target_cols).values
        targets = df[target_cols].values

        train_X, test_X = features[:split_point], features[split_point:]
        train_y, test_y = targets[:split_point], targets[split_point:]

        # Fit scalers
        scaled_train_X = self.feature_scaler.fit_transform(train_X)
        scaled_test_X = self.feature_scaler.transform(test_X)
        scaled_train_y = self.target_scaler.fit_transform(train_y)
        scaled_test_y = self.target_scaler.transform(test_y)

        # Create sequences
        X_train, y_train = self._create_sequences(scaled_train_X, scaled_train_y)
        X_test, y_test = self._create_sequences(scaled_test_X, scaled_test_y)

        return X_train, y_train, X_test, y_test

    def inverse_target(self, scaled_y):
        return self.target_scaler.inverse_transform(scaled_y)
