import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
import time


data = pd.read_csv('Diabetes.csv')
df = pd.DataFrame(data)

start = time.time()
KNN = KNeighborsClassifier()
parameters = {'n_neighbors':[1,2,3,4,5,6,7,8]}
grid = GridSearchCV(KNN, parameters, cv=250)
grid.fit(df.iloc[:, 0:21], df["Target"])
end = time.time()
print(grid.best_params_ ,"\t",end - start) 
