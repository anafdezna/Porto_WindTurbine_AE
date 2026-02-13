# -*- coding: utf-8 -*-
"""
Created on Thu May 21 09:18:33 2020

@author: 109457
"""

#import packages
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pandas as pd 

#IMPORT DATA
def import_data(loc):
   df = np.array(pd.read_excel(loc,nrows = None))
   return df
#) remove zero elements (whole row) from the data
def rem_zeros(Data):
    Xdata  = Data[np.all(Data != 0.0, axis=1)]
    Xdata = np.array(Xdata)
    return Xdata


def correct_nan_freqs(freqs):
    mean_freqs = np.nanmean(freqs,axis=1)
    for i in range(freqs.shape[0]):
        for j in range(freqs.shape[1]):
            if np.isnan(freqs[i, j]):
                freqs[i, j] = mean_freqs[i]
    return freqs
        

# Function to correct eigenmode sign for correspondence
def modeshape_sign(mode):
    mode_real = np.real(mode)
    max_pos  = np.argmax(np.abs(mode_real))
    correct_mode = mode
    if mode_real[max_pos] < 0:
        correct_mode = -1*mode
    else: 
        correct_mode = mode
        return correct_mode
    
# Function to calculate the mean of each coordinate of the modeshapes
def modeshape_mean(modeshapes):
    mean_modeshapes = np.zeros(shape = (modeshapes.shape[0], modeshapes.shape[1]))
    for i in range (modeshapes.shape[0]):
        mean_modeshapes = np.nanmean(modeshapes, axis = 2)
    return mean_modeshapes     

#Function to correct modes that are NaN
def correct_nan_modes(modes):  
    mean_modeshapes = modeshape_mean(modes)
    # Substitue NaN eigenmodes by the mean values
    for i in range(modes.shape[2]):
        for j in range(modes.shape[0]):
            if np.isnan(modes[j,:,i]).any():
                modes[j,:,i] = mean_modeshapes[j,:]
    return modes

def unit_rescaler(modes): 
    for i in range(modes.shape[0]):
        for j in range(modes.shape[2]):
            max_val = np.max(modes[i,:,j])
            modes[i,:,j] = modes[i,:,j]/max_val
    return modes


def Data_scaler(Xtrain):
    #to REscale in the interval [0.5, 1.5] the expression is for each variable: (x_k -xmin)/(xmax-xmin)+0.5 k = number of samples 
    A = (1.5-0.5)/2
    Xmins = np.min(Xtrain[~np.isnan(Xtrain).any(axis=1)], axis = 0)
    Xmaxs = np.max(Xtrain[~np.isnan(Xtrain).any(axis=1)], axis = 0)
    return Xmins, Xmaxs, A

def Data_rescaling(X_data, Xmins,Xmaxs,A):
    X_data_resc = np.zeros(shape = X_data.shape)
    for i in range(X_data.shape[0]):
        X_data_resc[i,:] = (X_data[i,:]- Xmins)/(Xmaxs - Xmins)+ A 
    return X_data_resc




# Standardize the data to zero mean and unit standard deviation by simply using the standard Scaler Operator 
#inputs:
    #Xtrain: is the dataset to fit/train the standardization model (means and stds are calculated from this dataset)
    #X: is any dataset to BE standardized based on the scaler model (standardization)
#Outputs: 
    #Xstd: is the desired standardized dataset  X. It may be both Xtrain and Xtest in DL
def standardization(Xtrain): 
    scaler = StandardScaler()
    std_model = scaler.fit(Xtrain)
    return std_model
# This is a different type of scaling: rescaling into a certain range 
def rescaling(Xtrain,lb,ub):
    scaler = MinMaxScaler(feature_range = (lb,ub))
    rescaling_model = scaler.fit(Xtrain)
    return rescaling_model