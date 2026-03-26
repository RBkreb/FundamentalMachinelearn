import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import rainbow 
from sklearn.model_selection import train_test_split #划分数据集
from sklearn.model_selection import cross_val_score  #交叉验证评分
from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import mean_squared_error #均方根误差
from sklearn.metrics import roc_curve, auc, recall_score, precision_score
from matplotlib import rcParams
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier  
from sklearn.svm import SVC   
from sklearn.ensemble import RandomForestClassifier 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.naive_bayes import GaussianNB   
import seaborn as sns

def show_split():
    print('训练集：')
    print(X_train)
    print(X_train.shape)
    print(y_train)
    print(y_train.shape)
    print('测试集：')
    print(X_test)
    print(X_test.shape)
    print(y_test)
    print(y_test.shape)

def zeroone(x):#0-1标准化                                   
    x=(x-np.min(x))/(np.max(x)-np.min(x))
    return x

def KNN_eva(X_train, y_train,X_test, y_test):#k近邻算法
    knn_scores = [] 
    for k in range(1,21):
        knn_classifier = KNeighborsClassifier(n_neighbors = k)
        knn_classifier.fit(X_train, y_train)
        knn_scores.append(knn_classifier.score(X_test, y_test))
    plt.plot([k for k in range(1, 21)], knn_scores, color = 'red')
    for i in range(1,21):
        plt.text(i, knn_scores[i-1],(i,round(knn_scores[i-1],2)))
    plt.xticks([i for i in range(1, 21)])
    plt.xlabel('Number of Neighbors (K)')
    plt.ylabel('Scores')
    plt.title('K Neighbors Classifier scores for different K values')
    plt.show()

def bestKNN(best_k):
    knn_best = KNeighborsClassifier(n_neighbors=best_k)
    knn_best.fit(X_train, y_train)
    y_pred_best = knn_best.predict(X_test)
    print(f"Best K value: {best_k}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_best))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    print("Accuracy Score:")
    print(accuracy_score(y_test, y_pred_best))

def SVM_eva():#支持向量机
    svc_scores = []
    kernels = ['linear', 'poly', 'rbf', 'sigmoid']
    for i in range(len(kernels)):
        svc_classifier = SVC(kernel = kernels[i])
        svc_classifier.fit(X_train, y_train)
        svc_scores.append(svc_classifier.score(X_test, y_test))
    colors = rainbow(np.linspace(0, 1, len(kernels)))
    plt.bar(kernels, svc_scores, color = 'green')
    for i in range(len(kernels)):
        plt.text(i, svc_scores[i], round(svc_scores[i],4))
    plt.xlabel('Kernels')
    plt.ylabel('Scores')
    plt.title('Support Vector Classifier scores for different kernels')
    plt.ylabel('Scores')
    plt.show()

def bestSVM():
    kernel="linear"
    svc_classifier=SVC(kernel=kernel)
    svc_classifier.fit(X_train,y_train)
    y_pred_best = svc_classifier.predict(X_test)
    print(f"Best kernel: {kernel}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_best))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    print("Accuracy Score:")
    print(accuracy_score(y_test, y_pred_best))

def NBayes_eva():#朴素贝叶斯
    nb_scores=[]
    for i in range(1, len(X.columns)+1):
        nb_classifier = GaussianNB (var_smoothing=10**(-i))
        nb_classifier.fit(X_train, y_train)
        nb_scores.append(nb_classifier.score(X_test,y_test))
    plt.plot([i for i in range(1, len(X.columns) + 1)], nb_scores, color='red')
    for i in range(1, len(X.columns)+1):
        plt.text(i,nb_scores[i-1],(-i,round(nb_scores[i-1],3)))
    plt.xticks([i for i in range(1,len(X.columns)+1)])
    plt.xlabel('var_smoothing(1e-i) ')
    plt.ylabel('Scores')
    plt.title('GaussianNB scores for different number of var_smoothing  ')
    plt.show()

def bestNBayes():
    smoothing=1e-5
    nb_classifier=GaussianNB(var_smoothing=smoothing)
    nb_classifier.fit(X_train,y_train)
    y_pred_best=nb_classifier.predict(X_test)
    print(f"Best Smoothing: {smoothing}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_best))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    print("Accuracy Score:")
    print(accuracy_score(y_test, y_pred_best))

def randforest_eva():#随机森林
    rf_scores = []
    estimators = [1,5,35, 50,75,100,150, 200,250,500,750, 1000]
    for i in estimators:
        rf_classifier = RandomForestClassifier(n_estimators = i, random_state = 0)
        rf_classifier.fit(X_train, y_train)
        rf_scores.append(rf_classifier.score(X_test, y_test))
    colors = rainbow(np.linspace(0, 1, len(estimators)))
    plt.bar([i for i in range(len(estimators))], rf_scores, color = 'green', width = 0.8)
    for i in range(len(estimators)):
        plt.text(i, rf_scores[i], round(rf_scores[i],4))
    plt.xticks([i for i in range(len(estimators))], [str(estimator) for estimator in estimators])
    plt.xlabel('Number of estimators')
    plt.ylabel('Scores')
    plt.title('Random Forest Classifier scores for different number of estimators')
    plt.show()

def bestrforest():
    bestnum=50
    rf_classifier=RandomForestClassifier(n_estimators = bestnum, random_state = 0)
    rf_classifier.fit(X_train,y_train)
    y_pred_best=rf_classifier.predict(X_test)
    print(f"Best forest size: {bestnum}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_best))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    print("Accuracy Score:")
    print(accuracy_score(y_test, y_pred_best))

dataset=pd.read_csv('SRC/heart.csv')
#划分训练集和测试集
X = dataset.drop(['target'], axis = 1)
y = dataset['target']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=0)    
#show_split()

x=zeroone(X).reset_index()

#KNN:0.75
#KNN_eva(X_train, y_train,X_test, y_test)
#best_K=17
#bestKNN(best_K)

#Linear_SVC:0.8132
#SVM_eva()
#bestSVM()

#Naive Bayes(1e-5):0.813
#NBayes_eva()
#bestNBayes()

#randomforest(50):0.8462
#randforest_eva()
#bestrforest()