#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np


df = pd.read_csv("C://Users//Ubaid//Desktop//student-por.csv")
df = pd.get_dummies(df, columns=["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian","activities","schoolsup","famsup","paid","nursery","higher","internet","romantic"])
df #Hot encoding cuz convertin string to numerical values

# In[2]:

# Dropping the duplicate rows
duplicate_rows_data = df[df.duplicated()]
print('number of duplicate rows: ', duplicate_rows_data.shape)
df = df.drop_duplicates()
number of duplicate rows:  (0, 59)


# In[3]:

#Dropping the missing or null values.
# Dropping the missing values.
df = df.dropna() 


# In[4]:

# Histogram of grades
plt.hist(df['G3'], bins = 14)
plt.xlabel('Grade')
plt.ylabel('Count')
plt.title('Distribution of Final Grades')


# In[5]:

from sklearn.model_selection import train_test_split

x = df.drop('G3', axis=1)
y = df['G3']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)


# In[6]:


from sklearn.linear_model import LinearRegression

lr_Obj = LinearRegression()
lr_Obj.fit(x_train, y_train)

y_pred = lr_Obj.predict(x_test)


# In[7]:


import matplotlib.pyplot as plt

plt.scatter(y_test, y_test, c='r')
plt.scatter(y_test, y_pred, c='b')
plt.xlabel('Actual grades',color='red')
plt.ylabel('Predicted grades',color='blue')
plt.show()


# In[8]:



from sklearn.metrics import mean_squared_error, r2_score

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean squared error:", mse)
print("R-squared score:", r2)


# In[9]:


from sklearn.ensemble import RandomForestRegressor
rfr = RandomForestRegressor()
rfr.fit(x_train, y_train)
y_preds = rfr.predict(x_test)
r2_score(y_test, y_preds)
mean_squared_error(y_test, y_preds)


# In[10]:


from sklearn.svm import SVR
svr = SVR()
svr.fit(x_train, y_train)
y_preds = svr.predict(x_test)
r2_score(y_test, y_preds)
mean_squared_error(y_test, y_preds)


# In[11]:


from sklearn.tree import DecisionTreeRegressor
dtr = DecisionTreeRegressor()
dtr.fit(x_train, y_train)
y_preds = dtr.predict(x_test)
r2_score(y_test, y_preds)
mean_squared_error(y_test, y_preds)

