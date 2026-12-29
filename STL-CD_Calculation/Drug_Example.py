from SimpleTree import Formula
from Traces import lineToTrace, Trace
from SimpleTree import Formula
from Traces import Time
import numpy as np
import pandas as pd
import re
import math

from SimpleTree import SimpleTree, Formula, DecisionTreeFormula
from collections import Counter
from Fun_Evaluation import BooleanGen, single_prob_cal, multi_prob_cal, TimeEva, EntropyCal, FormulaGen, find_max_value_and_index

def count_non_zero(matrix):
    count = 0
    for row in matrix:
        for element in row:
            if element != 0:
                count += 1
    return count


Traj_simple = './Dataset/Drug.txt'
Formula_path = './Formula/Drug_formula.txt'
Traj_len = 25
numTraj = 18

FormulaDF = FormulaGen(Formula_path,Traj_simple,numTraj,Traj_len)

numOfDim = FormulaDF['signalindex'].unique().shape[0]

formulacount = []
for indexkey in FormulaDF['signalindex'].unique():
    condition = FormulaDF['signalindex'] == indexkey
    formulacount.append(FormulaDF[condition].shape[0])

numOfForm = max(formulacount)

AllMat = np.empty((numOfDim,numOfDim),dtype=object)

print('data load is done')

indexlist = FormulaDF['signalindex'].unique()
for index_x in range(numOfDim):
    for index_y in range(numOfDim):
        if index_x == index_y:
            continue
        condition_x = FormulaDF['signalindex'] == index_x
        condition_y = FormulaDF['signalindex'] == index_y

        TEMat = np.zeros((numOfForm,numOfForm))
        
        causeDF = FormulaDF[condition_x]
        effectDF = FormulaDF[condition_y]
        
        count_cause = -1

        for a,causerow in causeDF.iterrows():
            count_cause = count_cause + 1
            count_effect = -1

            for b,effectrow in effectDF.iterrows():
                 count_effect = count_effect + 1

                 STL_1 = causerow['formula']   # Potential Cause
                 STL_2 = effectrow['formula']   # Potential Effect
         
                 sat_best_1,sat_worst_1,vio_best_1,vio_worst_1 = TimeEva(STL_1)
                 sat_best_2,sat_worst_2,vio_best_2,vio_worst_2 = TimeEva(STL_2)


                 if max(vio_worst_1,sat_worst_1) < min(vio_best_2,sat_best_2):
                     Boolean_1 = BooleanGen(STL_1,Traj_simple,numTraj,Traj_len)
                     Boolean_2 = BooleanGen(STL_2,Traj_simple,numTraj,Traj_len)


                    #  Hx,Hy,Hyp_y,Hyp_x,Hyp,Hyp_y_x = EntropyCal(Boolean_1,Boolean_2)

                     RatioTE = []
                     for index in range(numTraj):
                         Hx,Hy,Hyp_y,Hyp_x,Hyp,Hyp_y_x = EntropyCal(Boolean_1[index],Boolean_2[index],2)
                         if Hy == 0 or Hyp == 0:
                             RatioTE.append(0)
                         else:
                             RatioTE.append((Hyp_y + Hyp_x - Hyp - Hyp_y_x)/Hy)
                        
                         TEMat[count_cause,count_effect] = max(RatioTE)     

                    #  if Hx ==0 or Hy == 0:
                    #      TEMat[count_cause,count_effect] = np.nan             
                    #  else:
                    #      TEMat[count_cause,count_effect] =  Hyp_y + Hyp_x - Hyp - Hyp_y_x
                 else:
                     TEMat[count_cause,count_effect] = np.nan
        AllMat[index_x,index_y] = TEMat

matrix_no_nan = np.nan_to_num(AllMat[0,1], nan=0)

nonzero_count = np.count_nonzero(matrix_no_nan)

sumCauseMat = np.sum(matrix_no_nan,axis=1)

max_value, max_index = find_max_value_and_index(matrix_no_nan)

condition1 = FormulaDF['signalindex'] == 0
condition2 = FormulaDF['signalindex'] == 1

one = FormulaDF[condition1]
two = FormulaDF[condition2]
print('------------------------------------------------------------------------')

print('SumRatioTE:',sum(sum(matrix_no_nan)))
print('Max Value of 0-->1:',max_value,';Index is:',max_index)

matrix_no_nan = np.nan_to_num(AllMat[1,0], nan=0)

print(one['formula'].iloc[max_index[0]])
print(two['formula'].iloc[max_index[1]])

print('------------------------------------------------------------------------')

matrix_no_nan = np.nan_to_num(AllMat[1,0], nan=0)

nonzero_count = np.count_nonzero(matrix_no_nan)

max_value, max_index = find_max_value_and_index(matrix_no_nan)

print('SumRatioTE:',sum(sum(matrix_no_nan)))

print('Max Value of 1-->0:',max_value,';Index is:',max_index)
print(two['formula'].iloc[max_index[0]])
print(one['formula'].iloc[max_index[1]])