from SimpleTree import Formula
from Traces import Time


def TimeEva(STL):

    f = Formula.convertTextToFormula(STL)
    t = Time()
    sat_best = t.Sat_Best_Time(f)
    sat_worst = t.Sat_Worst_Time(f)
    vio_best = t.Vio_Best_Time(f)
    vio_worst = t.Vio_Worst_Time(f)
        
    return sat_best,sat_worst,vio_best,vio_worst

