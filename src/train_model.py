import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

DATA_PATH = r"D:\capstone\isl_project\processed_data"
MODEL_SAVE_PATH = r"D:\capstone\isl_project\isl_model.h5"

X = []
y = []

print("Loading processed sequences...")

for label in os.listdir(DATA_PATH):
    label_path = os.path.join(DATA_PATH, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):

        if file.endswith(".npy"):

            sequence = np.load(os.path.join(label_path, file))

            X.append(sequence)
            y.append(label)

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

num_classes = len(encoder.classes_)

y_encoded = tf.keras.utils.to_categorical(y_encoded)

# Save class names
np.save("gesture_classes.npy", encoder.classes_)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# =============================
# MODEL
# =============================

model = Sequential()

model.add(LSTM(32, return_sequences=True, input_shape=(30,126)))
model.add(Dropout(0.3))
model.add(BatchNormalization())

model.add(LSTM(16))
model.add(Dropout(0.3))

model.add(Dense(32, activation="relu"))
model.add(Dense(num_classes, activation="softmax"))

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=8,
    min_lr=1e-5
)

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=8,
    callbacks=[early_stop, reduce_lr]
)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", acc)

model.save(MODEL_SAVE_PATH)

print("Model saved:", MODEL_SAVE_PATH)
