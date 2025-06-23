import os, sys, pickle
import numpy as np

with open('pickle_jar/sim1/result.pkl', 'rb') as handle:
    result_dict = pickle.load(handle) 
