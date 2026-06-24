import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model
df=pd.read_csv('salary_dataset.csv')
plt.xlabel('Years Experience', color='red')
plt.ylabel('Salary' , color='red')
plt.scatter(df.YearsExperience, df.Salary)
lr = linear_model.LinearRegression()
lr.fit(df[['YearsExperience']], df.Salary)
result = lr.predict(pd.DataFrame([[9.2]], columns=['YearsExperience']))
print("Predicted Salary:", result[0])
print(lr.score(df[['YearsExperience']],df.Salary))
plt.plot(df.YearsExperience, lr.predict(df[['YearsExperience']]), color='blue')
plt.show()