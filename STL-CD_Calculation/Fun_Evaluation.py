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

def BooleanGen(STL,Path_Data,n,T):
    #  f = Formula.convertTextToFormula("G[0,1](x0>0)")
    #  file1 = open('../TempLogln/output.txt', 'r')
     f = Formula.convertTextToFormula(STL)
     file1 = open(Path_Data, 'r')
     Lines = file1.readlines()
    # n is the number of the trajectories 
    # T is the number of time-steps    

     data = np.empty([n, T])
     counter = 0
     for line in Lines:     

         [trace, trace2,num] = lineToTrace(line) # convert the trajectory to T by n array. T is the number of the time steps, m is the dimemsion of the trajectiry 

         for i in range(0,T):
             b = Trace(trace2).evaluateFormulaOnTraceSTL(f,i)  # evaluate the truth value of formula f at time a given time step
             data[counter,i]=b
         counter = counter+1
     return data


def multi_prob_cal(sequence):
     Entropy = 0
     element_counts = Counter(map(tuple, sequence))
     countarray = []
     for element, count in element_counts.items():
         countarray.append(count)
         Entropy = 0
     for counts in countarray:
         prob = counts/sum(countarray)
         Entropy = Entropy - prob*math.log2(prob)

     return Entropy

def single_prob_cal(sequence):
     element_counts = Counter(sequence)
     countarray = []
     Entropy = 0

     for element, count in element_counts.items():
         countarray.append(count)
     for counts in countarray:
         prob = counts/sum(countarray)
         Entropy = Entropy - prob*math.log2(prob)
     return Entropy

def TimeEva(STL):

    f = Formula.convertTextToFormula(STL)
    t = Time()
    sat_best = t.Sat_Best_Time(f)
    sat_worst = t.Sat_Worst_Time(f)
    vio_best = t.Vio_Best_Time(f)
    vio_worst = t.Vio_Worst_Time(f)
        
    return sat_best,sat_worst,vio_best,vio_worst


def EntropyCal(Boolean_1,Boolean_2,tau):

    x = Boolean_1[0:-tau]
    y = Boolean_2[0:-tau]
    yp = Boolean_2[tau-1:-1]

    Hx = single_prob_cal(x)
    Hy = single_prob_cal(y)
    Hyp = single_prob_cal(yp)

    Hyp_x = multi_prob_cal(np.column_stack((yp,x)))
    Hyp_y = multi_prob_cal(np.column_stack((yp,y)))
    Hyp_y_x = multi_prob_cal(np.column_stack((yp,y,x)))

    return Hx,Hy,Hyp_y,Hyp_x,Hyp,Hyp_y_x


def FormulaGen(file_path,Traj_path,Traj_num,Traj_len):
    AllFormula = {'signalindex':[],'formula':[],'Boolean_Mat':[]}
    AllFormula = pd.DataFrame(AllFormula)

    pattern = r'\$\(([GF])_{\[(\d+),(\d+)\)} x_{(\d+)}([<>])(-?\d+(\.\d+)?)\) \$'
    with open(file_path, 'r') as file:
        for line in file:
             

             input_string = line.strip()

             match = re.match(pattern, input_string)

             if match:
                 TL_symbol, time_start, time_end, num_dimension,compare, threshold, threshold_float = match.groups()
                 new_fomular = f'{TL_symbol}[{time_start},{int(time_end)-1}](x{int(num_dimension)-1}{compare}{threshold})'
    # print(f'{TL_symbol}[{time_start},{time_end}](x{num_dimension}{compare}{threshold})')
                 BooleanMat = BooleanGen(new_fomular,Traj_path,Traj_num,Traj_len)

                 new_row = {'signalindex':int(int(num_dimension)-1),'formula':new_fomular,'Boolean_Mat':BooleanMat}
            
                 AllFormula = AllFormula.append(new_row, ignore_index=True)
    return(AllFormula)

def find_max_value_and_index(matrix):
    max_value = float('-inf')
    max_index = None

    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] > max_value:
                max_value = matrix[i][j]
                max_index = (i, j)

    return max_value, max_index
