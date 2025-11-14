import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from logisticRegression import logistic_regression_model
from randomForest import random_forest_model
from svm import svm_model
# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------

# Carico il dataset
dataset = pd.read_csv("./Data/creditcard.csv")
targetClass = "Class"

# Creo una copia in caso mi servisse l'originale
nuovo_dataset = dataset.copy()
# uso Z-score scaling da sklearn (Il perchè è descritto nel paper)
nuovo_dataset["Amount"] = RobustScaler().fit_transform(
    nuovo_dataset["Amount"].to_numpy().reshape(-1, 1)
)
# # uso Min-max scaling (Il perchè è descritto nel paper) non serve importarlo da sklearn
time = nuovo_dataset["Time"]
nuovo_dataset["Time"] = (time - time.min()) / (time.max() - time.min())


# --------------------------------------------------
# DATA SPLIT IN TRAIN , TEST E VALIDATION DATASETS
# --------------------------------------------------

# Riproducibilità
ID = 2112632

# Separo le feature dall variabile target e creo i due dataset nuvi, utilizzo train_test_split
# con stratify per dividere il dataset in modo da mantenere il rapporto della variabile target
# e il dataset originale. Inoltre train_test_split applica in automatico un shuffle del dataset
X, y = nuovo_dataset.drop(columns=targetClass), nuovo_dataset[targetClass]

# Training set
X_train, X_test_and_val, y_train, y_test_and_val = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=ID
)
# Validation set e Test set
X_val, X_test, y_val, y_test = train_test_split(
    X_test_and_val,
    y_test_and_val,
    test_size=0.3,
    stratify=y_test_and_val,
    random_state=ID,
)

# Verifico che le proporzioni nel dataset mi soddisfino
print("\n-------------- DATA SPLIT --------------")
print("\nDistribuzione variabile target nel training set (70%):")
print(y_train.value_counts())
print("\nDistribuzione variabile target nel val set (20%):")
print(y_val.value_counts())
print("\nDistribuzione variabile target nel test set (10%):")
print(y_test.value_counts())


# --------------------------------------------------
# MODEL TRAINING E TEST
# --------------------------------------------------

print("\n-------------- MODEL TRAINING --------------")

# Per allenare un modello con gli iperparametri custom ho creato un semplice metodo per ognuno di quelli scelti in modo da rendere più flessibile
# e semplice la procedura
# print("\nRandom Forest Iterations")
# random_forest_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID}, 
#     title="Random_Forest_Iter_1",
# )
# random_forest_model(
#     X_train,
#     X_test,
#     y_train,
#     y_test,
#     options={"random_state": ID, "class_weight": "balanced_subsample"},
#     title="Random_Forest_Iter_2_BL_SA",
# )
# random_forest_model(
#     X_train,
#     X_test,
#     y_train,
#     y_test,
#     options={"random_state": ID, 'class_weight': 'balanced_subsample', 'max_depth': 20, 'max_features': 'sqrt', 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 200},
#     title="Random_Forest_Grid_Search_FINAL_TEST",
# )

# print("\nLogistic Regression Iterations")
# logistic_regression_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID},
#     title="Logistic_Regression_Iter_1",
# )
# logistic_regression_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID, "class_weight": "balanced"},
#     title="Logistic_Regression_Iter_2",
# )

# print("\nSVM Iterations")
# svm_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID,'probability':True},
#     title="SVM_Kernel_RBF_Iter_1",
# )
# svm_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID,'C':50, "class_weight": "balanced",'probability':True},
#     title="SVM_Kernel_RBF_Iter_2",
# )
# svm_model(
#     X_train,
#     X_val,
#     y_train,
#     y_val,
#     options={"random_state": ID,'C':50, "class_weight": "balanced",'probability':True},
#     title="SVM_Kernel_RBF_Iter_2_C_test_50",
# )

# --------------------------------------------------
# FINETUNING E GRIDSEARCH
# --------------------------------------------------

# Unisco il training e validation set per poter sfruttare al meglio i dati, dopo otterò il risultato migliore
# X_train_grid_search = pd.concat([X_train, X_val], axis=0)
# y_train_grid_search = pd.concat([y_train, y_val], axis=0)

# Iperparametri utilizzati per la ricerca del modello migliore
# parametri_random_forest = {
#     'n_estimators':[30,60,100,200],
#     'max_depth':[10,20,None],
#     'class_weight':['balanced_subsample'],
#     'min_samples_split':[2,5,10],
#     'min_samples_leaf':[1,2,5],
#     'max_features':['sqrt','log2',None],
#     'random_state':[ID],
# }

# grid_search_random_forest = GridSearchCV(
#     estimator=RandomForestClassifier(),
#     param_grid=parametri_random_forest,
#     cv=3,
#     n_jobs=-1,
#     verbose=2,
#     scoring='f1'
# )

# grid_search_random_forest.fit(X_train_grid_search,y_train_grid_search)

# print('Random Forest migliori parametri:', grid_search_random_forest.best_params_)
# print('Random Forest best estimator:', grid_search_random_forest.best_estimator_)
# print('Random Forest best score:', grid_search_random_forest.best_score_)

# print(f'Best score: {grid_search_random_forest.best_score_:0.3f}')
# print('Best migliori parametri:')
# best_parameters = grid_search_random_forest.best_estimator_.get_params()
# for param_name in sorted(parametri_random_forest.keys()):
#     print('\t%s: %r' % (param_name, best_parameters[param_name]))
