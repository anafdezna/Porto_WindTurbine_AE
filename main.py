# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 16:15:03 2026

@author: anafd
"""
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from MODULES.PREPROCESSING.preprocessing_SCADAmodal import  preprocessing_interface


X_train, X_val, X_test, Y_train, Y_val, Y_test= preprocessing_interface()

# ==========================================
# 2. NEURAL NETWORK ARCHITECTURE
# ==========================================
def build_model(input_shape, output_shape):
    model = models.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(1024, activation='relu', kernel_initializer="he_uniform"),
        layers.Dropout(0.1), # Regularization
        layers.Dense(1024, activation='relu', kernel_initializer="he_uniform"),
        layers.Dense(256, activation='relu', kernel_initializer="he_uniform"),
        # Output layer with 2 neurons (Mode 1 and Mode 2)
        # Linear activation is standard for regression
        layers.Dense(output_shape, activation='linear')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_model(X_train.shape[1], Y_train.shape[1])
model.summary()

# ==========================================
# 3. TRAINING
# ==========================================
# Early stopping helps prevent overfitting by stopping when validation loss plateaus
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=100, 
    restore_best_weights=True
)

history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=1000,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# 4. PREDICTIONS AND EVALUATION
# ==========================================
Y_pred = model.predict(X_val)

# Calculate R2 for each output
r2_mode1 = r2_score(Y_val[:, 0], Y_pred[:, 0])
# r2_mode2 = r2_score(Y_val[:, 1], Y_pred[:, 1])

# ==========================================
# 5. VISUALIZATION
# ==========================================
plt.figure(figsize=(15, 10))

# --- Plot 1: Loss Evolution ---
plt.subplot(2, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss (MSE) Evolution')

plt.xscale('log')
plt.yscale('log')

plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# --- Plot 2: Cross Plot Mode 1 ---
plt.subplot(2, 2, 3)
plt.scatter(Y_val[:, 0], Y_pred[:, 0], alpha=0.4, color='blue', s=10)
plt.plot([Y_val[:, 0].min(), Y_val[:, 0].max()], [Y_val[:, 0].min(), Y_val[:, 0].max()], 'r--', lw=2)
plt.title(f'Mode 1: True vs Predicted\n$R^2$ = {r2_mode1:.4f}')
plt.xlabel('True Frequencies (Hz)')
plt.ylabel('Predicted Frequencies (Hz)')
plt.grid(True, alpha=0.3)

# # --- Plot 3: Cross Plot Mode 2 ---
# plt.subplot(2, 2, 4)
# plt.scatter(Y_val[:, 1], Y_pred[:, 1], alpha=0.4, color='green', s=10)
# plt.plot([Y_val[:, 1].min(), Y_val[:, 1].max()], [Y_val[:, 1].min(), Y_val[:, 1].max()], 'r--', lw=2)
# plt.title(f'Mode 2: True vs Predicted\n$R^2$ = {r2_mode2:.4f}')
# plt.xlabel('True Frequencies (Hz)')
# plt.ylabel('Predicted Frequencies (Hz)')
# plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\nResults Summary:")
print(f"Mode 1 R2 Score: {r2_mode1:.4f}")
print(f"Mode 2 R2 Score: {r2_mode2:.4f}")