import multiprocessing as mul
import multiprocessing as Process

import multiprocessing
import time
from SimpleTree import Formula
from Traces import lineToTrace, Trace
from SimpleTree import Formula
from Traces import Time
import numpy as np
import pandas as pd
import re
import math
from tqdm import trange
from tqdm import tqdm
import time

from SimpleTree import SimpleTree, Formula, DecisionTreeFormula
from collections import Counter
from Fun_Evaluation import BooleanGen, single_prob_cal, multi_prob_cal, TimeEva, EntropyCal, FormulaGen, find_max_value_and_index

def find_max_value_and_index(matrix):
    max_value = float('-inf')
    max_index = None

    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] > max_value:
                max_value = matrix[i][j]
                max_index = (i, j)

    return max_value, max_index


def FormulaGen_data():
     Traj_simple = './Dataset/Vehicle Dataset.txt'
     Formula_path = './Formula/analysis_5.txt'
    #  Formula_path = './Formula/Vehicle_final_formula_small.txt'

     Traj_len = 3000
     Traj_num = 9

     FormulaDF = FormulaGen(Formula_path,Traj_simple,Traj_num,Traj_len)

     numOfDim = FormulaDF['signalindex'].unique().shape[0]

     formulacount = []
     for indexkey in FormulaDF['signalindex'].unique():
         condition = FormulaDF['signalindex'] == indexkey
         formulacount.append(FormulaDF[condition].shape[0])

     numOfForm = max(formulacount)

     AllMat = np.empty((numOfDim,numOfDim),dtype=object)

     print('data load is done')
     print(FormulaDF)
     return FormulaDF,numOfForm

def count_non_zero(matrix):
    count = 0
    for row in matrix:
        for element in row:
            if element != 0:
                count += 1
    return count


def SumRatioCalcu(index_xy,FormulaDF,numOfForm,Traj_num):
     index_x = index_xy[0]
     index_y = index_xy[1]
     
     Traj_len = 3000
     Traj_num = 9
     indexlist = FormulaDF['signalindex'].unique()

     condition_x = FormulaDF['signalindex'] == index_x
     condition_y = FormulaDF['signalindex'] == index_y

     TEMat = np.zeros((numOfForm,numOfForm))
        
     causeDF = FormulaDF[condition_x]
     effectDF = FormulaDF[condition_y]
        
     count_cause = -1

     for a,causerow in causeDF.iterrows():
         count_cause = count_cause + 1
         count_effect = -1

         STL_1 = causerow['formula']   # Potential Cause

         sat_best_1,sat_worst_1,vio_best_1,vio_worst_1 = TimeEva(STL_1)


         for b,effectrow in effectDF.iterrows():
                 count_effect = count_effect + 1

                 STL_2 = effectrow['formula']   # Potential Effect
         
                 sat_best_2,sat_worst_2,vio_best_2,vio_worst_2 = TimeEva(STL_2)

                 if max(vio_worst_1,sat_worst_1) < min(vio_best_2,sat_best_2):
                     Boolean_1 = list(causerow['Boolean_Mat'])
                    #  print(Boolean_1)
                     Boolean_2 = effectrow['Boolean_Mat']
                    #  Hx,Hy,Hyp_y,Hyp_x,Hyp,Hyp_y_x = EntropyCal(Boolean_1,Boolean_2)

                     RatioTE = []
                     for index in range(Traj_num):
                         Hx,Hy,Hyp_y,Hyp_x,Hyp,Hyp_y_x = EntropyCal(Boolean_1[index],Boolean_2[index],10)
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
                     TEMat[count_cause,count_effect] = 0
     return TEMat

def main():
    pairs = [[0,1],[0,2],[0,3],[1,0],[1,2],[1,3],[2,0],[2,1],[2,3],[3,0],[3,1],[3,2]]
    NUM_PROCESSES = 10

    Traj_num = 9
    # FormulaDF = pd.read_csv('Convert_Formula_small.csv')
    numOfDim = FormulaDF['signalindex'].unique().shape[0]


    formulacount = []
    for indexkey in FormulaDF['signalindex'].unique():
         condition = FormulaDF['signalindex'] == indexkey
         formulacount.append(FormulaDF[condition].shape[0])

    numOfForm = max(formulacount)
    print(numOfForm)

    pool = multiprocessing.Pool(processes=NUM_PROCESSES)
    results = [pool.apply_async(SumRatioCalcu, (index_xy, FormulaDF,numOfForm,Traj_num)) for index_xy in pairs]
    
    count = 0
    sumMat = np.zeros((numOfDim,numOfDim))

    for result in results:
        index_x = pairs[count][0]
        index_y  =pairs[count][1]

        sumMat[index_x,index_y] = sum(sum((result.get())))
        max_value, max_index = find_max_value_and_index(result.get())

        condition1 = FormulaDF['signalindex'] == index_x
        condition2 = FormulaDF['signalindex'] == index_y

        one = FormulaDF[condition1]
        two = FormulaDF[condition2]

        print(pairs[count],'MaxValue:',max_value,'Formula Pairs:,',max_index,'--------------------------------------------------------')
        # print((result.get()))
        print(one['formula'].iloc[max_index[0]])
        print(two['formula'].iloc[max_index[1]])

        count = count + 1
    print('--------------------------------------------------')
    print(sumMat)

    

if __name__ == '__main__':
    start_time = time.time() 
    FormulaDF,numOfForm = FormulaGen_data()

    main()
    end_time = time.time()
    print("Running Time:", start_time - end_time)

