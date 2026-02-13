#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 12 15:07:58 2022

@author: ana
"""
#IMPORT PACKAGES
import os 
import numpy as np
# import pandas as pd
# import seaborn as sns
from MODULES.CLOUD_SCRIPTS.LOAD_DATA import import_excel_file, import_csv_file, import_txt_file, import_mat_file

def load_dataset(filepath, key):
    # datanumpy  = np.load(loc) #to import from npy 

    shear = filepath.split('.')[1] 
    if shear == 'mat': 
        Data = import_mat_file(filepath, key)
    elif shear == 'xlsx': 
        Data = import_excel_file(filepath)
    elif shear == 'csv':
        Data = import_csv_file(filepath)
    elif shear =='txt':
        Data = import_txt_file(filepath)
    else:
        print('Incorrect input data format')
    return Data
filepath = os.path.join("ord_ratios_and_damages", "damage_ratios.mat")
DATA = load_dataset(filepath, 'damage_ratios')

