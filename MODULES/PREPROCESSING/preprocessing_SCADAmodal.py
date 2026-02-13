#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun  1 13:39:28 2023

@author: afernandez
"""
#To remove nan values: Data = Dataf[~np.isnan(Dataf).any(axis=1)]
#import packages
import os
import numpy as np
# from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from MODULES.PREPROCESSING.preprocessing_tools import standardization, rescaling,correct_nan_freqs, modeshape_sign, correct_nan_modes, Data_scaler, Data_rescaling
from matplotlib import pyplot as plt
#######################################################################################################################

def preprocessing():
    #Import/load data
    freqs_path = os.path.join("Data", "Data_current_npy_files", "freq.npy")
    modes_path = os.path.join("Data", "Data_current_npy_files", "shape.npy")
    SCADA_path  = os.path.join("Data", "Data_current_npy_files", "scada.npy")
    DataFreqs = np.load(freqs_path)
    Datam = np.load(modes_path)
    Data_SCADA = np.load(SCADA_path)

    # Data_SCADA = Data_SCADA[1:,(12,16)] # select the specific scada features you would like to use. 
    # Other choices: 
    # Data_SCADA = Data_SCADA[1:,:]
    Data_SCADA = Data_SCADA[1:,(5,8,11,12,13,16)]
    # Data_SCADA = Data_SCADA[1:,(5,11,13,16)]
    # n_modes = [1,5,20] # Select modes with higher identification rate (AFTER DISCUSSION) 
    # n_modes = [1,5,7,18,20] # Select modes with higher identification rate (AFTER DISCUSSION). These are: 2,6,8,19,21
  
    n_modes = [5] # Select modes with higher identification rate (AFTER DISCUSSION). These are: 2,6,8,19,21
  
    
    # Dataf = DataFreqs
    Dataf = DataFreqs[1:,n_modes] 

    
    Datam = np.real(Datam)
    Datam = Datam[n_modes,:,:]
    eigenmodes6points = Datam[:,:,1:]
    # ### SELECTING THE MODAL CORDINATES WITH DIRECTIONS ASSOCIATED TO BEST IDENTIFIED MODES 
    # #First position indicates the number of modes (selected modes to work with), the second position indicates the coordinates, and the third position is the sample number (N)
    
    # SELECTING THE DOMINANT DIRECTION:
    # here we create a tensor initially filled as zeros, and then we add only the coordinates of the FA or SS direction, depending on the case. 
    # the eigenmodes6points contain the three coordinates for both the FA and SS directions, whereas eigenmodes are reduced to simply one direction, either FA or SS. 
    # Coordinates at positions [0,2,4] correspond to FA(X') and positions [1,3,5] to SS(Y')
    
    eigenmodes = np.zeros(shape = (eigenmodes6points.shape[0], 3, eigenmodes6points.shape[2]))
    eigenmodes[0,:,:] = eigenmodes6points[0,(1,3,5),:]
    # eigenmodes[1,:,:] = eigenmodes6points[1,(0,2,4),:]
    # eigenmodes[2,:,:] = eigenmodes6points[2,(1,3,5),:]
    # eigenmodes[3,:,:] = eigenmodes6points[3,(1,3,5),:]
    # eigenmodes[4,:,:] = eigenmodes6points[4,(0,2,4),:]
    
    Datam = eigenmodes.transpose(2,0,1)
    
    # DECIDE WHAT FEATURES YOU WANT TO USE: (a) only eigenfrequencies, (b) eigenfrequencies and modes, (c) eigenfrequencies, modes, and scada, ...
    # modal_data = np.hstack((Dataf,Datam))
    modal_data = Dataf # HEre we were only using the frequencies. 
        
    # # #correct the sign of the eigenmodes for consistency 
    # # for i in range(datam.shape[2]):
    # #     for j in range(datam.shape[0]):
    # #         mode = datam[j,:,i]
    # #         datam[j,:,i] = modeshape_sign(mode)
    
    
    # # for i in range(Modes_real.shape[0]):
    # #     for j in range(Modes_real.shape[2]):
    # #         mode = Modes_real[i,:,j]
    # #         max_pos = np.argmax(np.abs(mode))
    # #         if mode[max_pos] < 0:
    # #             correct_mode = mode*-1
    # #         else:
    # #             correct_mode = mode
    # #         Modes_real[i,:,j] = correct_mode

    # Modes_real = Modes_real.reshape((Modes_real.shape[0]*Modes_real.shape[1], Modes_real.shape[2]))  
    # Modes_real = np.transpose(Modes_real)
    
   
    return modal_data, Data_SCADA


def train_val_test(Dataset):
    
    # We take the first 90% of the data (we do not randomly mix the data but take the first period for training and the last period for test)
    Data = Dataset[0:(int(np.round(0.9*Dataset.shape[0]))-0),:] #For TRAINING+VALIDATION
    Data_test = Dataset[(int(np.round(0.9*Dataset.shape[0]))+1):Dataset.shape[0]] #FOR TESTING

    train_dim = 0.85
    Data_train, Data_val = train_test_split(Data, test_size = 1-train_dim, random_state = 1234)
    
    return Data_train, Data_val, Data_test


#################################################################################################################################
def preprocessing_interface():
    Y_dataset, X_dataset = preprocessing()
    # Y_dataset = Y_dataset[modeID, :,:] #take the mode shape you want to work with
    Dataset = np.hstack((X_dataset,Y_dataset))
    non_nan_rows_mask = np.all(~np.isnan(Dataset), axis=1) # clean the data to remove rows with nan values. 

    # Filter out rows with any zeros
    Dataf = Dataset[non_nan_rows_mask]
    Data_train, Data_val, Data_test = train_val_test(Dataf)
    
    
    Xtrain, Xval, Xtest  = Data_train[:,0:X_dataset.shape[1]], Data_val[:,0:X_dataset.shape[1]], Data_test[:,0:X_dataset.shape[1]]
    Ytrain, Yval, Ytest = Data_train[:, X_dataset.shape[1]:], Data_val[:, X_dataset.shape[1]:], Data_test[:, X_dataset.shape[1]:]
    
    Xmins, Xmaxs, A = Data_scaler(Xtrain)
    Xtrain_std = Data_rescaling(Xtrain, Xmins,Xmaxs,A)
    Xval_std = Data_rescaling(Xval, Xmins,Xmaxs,A)
    Xtest_std = Data_rescaling(Xtest, Xmins,Xmaxs,A)
    
    # Xtest_dam_std = Data_rescaling(Xtest_dam, Xmins,Xmaxs,A)
    
    # Ymins, Ymaxs, B = Data_scaler(Ytrain)
    # Ytrain_std = Data_rescaling(Ytrain, Ymins,Ymaxs,B)
    # Yval_std = Data_rescaling(Yval, Ymins,Ymaxs,B)
    # Ytest_std = Data_rescaling(Ytest, Ymins,Ymaxs,B)
    Ytrain_std, Yval_std, Ytest_std = Ytrain, Yval, Ytest

    return Xtrain_std, Xval_std, Xtest_std, Ytrain_std, Yval_std, Ytest_std


# modeshapes  = np.load(os.path.join("Data", "Data_current_npy_files", "modes.npy"))

