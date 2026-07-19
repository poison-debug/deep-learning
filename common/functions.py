import numpy as np

# 激活函数

# 阶跃函数

def step_function(x):
    return np.array([1 if x > 0 else 0 for x in x])














if __name__=='__main__':
    print(step_function(np.array([0,1])))
    print(step_function(np.array([0,1])))



