import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import rainbow 
from matplotlib import rcParams
import seaborn as sns

dataset=pd.read_csv('SRC/heart.csv')
'''print(dataset.head())#头部样例
print(dataset.info())#每列数据信息
print(dataset.duplicated())#重复函数检查
print(pd.isnull(dataset).any())#缺失数据检查
print(dataset.describe())#默认统计'''

#年龄分布
'''g=sns.countplot(x='age',data=dataset[dataset["target"]==0],color='green')
g.set_title('distribution for age')
rcParams['figure.figsize']=18,6
plt.xlabel('age')
plt.ylabel('Count')
plt.show()'''
#性别分布
'''g=sns.countplot(x='sex',data=dataset,color='green',hue='target')
plt.legend(['no','yes'])
g.set_title('sex distribution for heart attack')
rcParams['figure.figsize']=10,6
plt.xlabel('sex')
plt.ylabel('Count')
plt.show()'''
#胸痛类型cp，4种类型（0-3）
'''pd.crosstab(dataset.cp,dataset.target).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('cp,(0=TypicalAngina,1=AtypicalAngina,2=NotAngina,3=None)')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('Cp distribution for heart attack')
plt.show()'''
#入院前的静息血压
'''sns.countplot(x='trestbps',data=dataset,hue='target')
plt.show()'''
#患者血清胆固醇含量
'''sns.displot(dataset[dataset["target"]==1]['chol'].dropna(),kde=True,color='green',bins=10)
plt.show()'''
#空腹血糖大于120mg/dl(fbs)，1：是，0：否
'''pd.crosstab(dataset.fbs,dataset.target).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('fbs(1=yes,0=no)')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('fbs distribution for heart attack')
plt.show()'''
#静态心电图(restecg)0正常1微高2过速
'''pd.crosstab(dataset["restecg"],dataset["target"]).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('restecg(1=yes,0=no)')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('restecg for heart attack')
plt.show()'''
#心率与年龄的关系
'''plt.scatter(x=dataset.age[dataset.target==0],y=dataset.thalach[dataset.target==0],color='green')#没病的
plt.scatter(x=dataset.age[dataset.target==1],y=dataset.thalach[dataset.target==1],color='red')#有病的
plt.legend(['no','yes'])
plt.xlabel('Age')
plt.ylabel('Maximum Heart Rate')
plt.show()'''
'''datarate=[dataset["thalach"][dataset["target"]==1],
        dataset["thalach"][dataset["target"]==0],]
ax=plt.subplot()
ax.boxplot(datarate)
ax.set_xticklabels(['thalach[target==1]','thalach[target==0]'])
plt.xlabel("kind")
plt.ylabel("heartrate")
plt.show()'''
#运动诱发心绞痛exang,1:是，0:否
#print(dataset[dataset["exang"]==1][dataset["target"]==1])
'''pd.crosstab(dataset.exang,dataset.target).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('exang(1=yes,0=no)')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('exang distribution for heart attack')
plt.show()'''
#运动引起的ST段最高值斜率
'''pd.crosstab(dataset.slope,dataset.target).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('slopre')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('slope distribution for heart attack')
plt.show()'''
#通过荧光技术显示出来的主要血管数量
'''sns.displot(dataset['ca'].dropna(),kde=True,color='green',bins=10)
plt.show()'''
#地中海贫血thal，1：正常，2：固定缺陷，3：可逆性缺陷
'''pd.crosstab(dataset.thal,dataset.target).plot(kind='bar',figsize=(6,6),color=['green','red'])
plt.xticks(fontsize=15,rotation=30,color='blue')
plt.xlabel('thal')
plt.ylabel('Count')
plt.legend(['no','yes'])
plt.title('thal distribution for heart attack')
plt.show()'''
#关系热力图
'''plt.figure(figsize=(14,14))
sns.heatmap(dataset.corr(),annot=True,cmap='coolwarm',linewidths=.1)
plt.show()'''