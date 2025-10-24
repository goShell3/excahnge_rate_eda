import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

class LSTMModel:
    
    def __init__(self, input_shape, output_dim, lstm_units=64, dropout_rate=0.2):
        self.input_shape = input_shape   # (timesteps, features)
        self.output_dim = output_dim     # e.g., 2 for buy/sell
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = self._build_model()

    def _build_model(self):
        model = Sequential()
        model.add(LSTM(self.lstm_units, return_sequences=True, input_shape=self.input_shape))
        model.add(Dropout(self.dropout_rate))
        model.add(LSTM(self.lstm_units, return_sequences=False))
        model.add(Dropout(self.dropout_rate))
        model.add(Dense(self.output_dim))  # Predict both buy & sell
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        return history
    
    def predict(self, X_test):
        return self.model.predict(X_test)
    
    def save_model(self, file_path: str):
        self.model.save(file_path)
        
    def load_model(self, file_path: str):
        self.model = tf.keras.models.load_model(file_path)
