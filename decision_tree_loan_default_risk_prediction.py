# %%
import pandas as pd
import graphviz
from sklearn.tree import export_graphviz
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score
from sklearn.metrics import f1_score,confusion_matrix,classification_report

# %%
import os

# German Credit (Statlog) dataset from the UCI ML Repository.
# Place `german.data` next to this notebook, or it is downloaded from UCI.
DATA_PATH = "german.data"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
df = pd.read_csv(DATA_PATH if os.path.exists(DATA_PATH) else DATA_URL, sep=" ", header=None)

# %%
# Gibving columns to a meaningfull name  collected thorugh the dataset.doc
df.columns = ["Chekcing_amount","Duration(months)","Credit_history","Purpose"
              ,"Credit_amount","Saving_acount","Employment_since",
              "Installment_rate","Personalstatus_Sex","Guarantors",
              "Residence_since","Property","Age","installment_plan",
              "Housing","existing_credits","Job","People_liable","Telephone",
              "forigen_worker","target"]
df

# %%
df["target"].value_counts()

# %%
# Mapping two categorical Column into 0's and 1's
df["target"] = df["target"].map({1:0,2:1}) # after ,apping 1=able 2=not able
df["forigen_worker"] = df["forigen_worker"].map({"A201":1 , "A202":0})
df["Telephone"] = df["Telephone"].map({"A191":0 , "A192":1})

# %%
#  Testing is any null values in data or is it clean ?
df.isnull().sum()

# %%
X = df.drop("target",axis=1)
y = df["target"]

# %%
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# %%
ohe = OneHotEncoder(drop="first",sparse_output=False)
categorical_columns = ["Job","Housing","installment_plan","Property",
                                "Guarantors","Personalstatus_Sex","Employment_since",
                                "Saving_acount","Purpose","Credit_history",
                                "Chekcing_amount"]
x_train_encoded = ohe.fit_transform(x_train[categorical_columns])
x_test_encoded = ohe.transform(x_test[categorical_columns])

# %%
x_train_encoded = pd.DataFrame(x_train_encoded, 
                          columns=ohe.get_feature_names_out(),
                          index=x_train.index)
x_test_encoded = pd.DataFrame(x_test_encoded ,
                          columns=ohe.get_feature_names_out(),
                          index=x_test.index)

# %%
x_train = pd.concat([x_train,x_train_encoded],axis=1)
x_test = pd.concat([x_test,x_test_encoded],axis=1)

# %%
x_test.drop(columns=categorical_columns,inplace=True)
x_train.drop(columns=categorical_columns,inplace=True)

# %%
# With imbalanced weights see how it works
for i in range(4,25):
    model = DecisionTreeClassifier(max_depth=i,random_state=42)
    model.fit(x_train,y_train)
    y_pred = model.predict(x_test)
    recall = recall_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    accuracy = accuracy_score(y_test,y_pred)
    print("\n\nDepth: ",i)
    print("Accuracy: ",accuracy)
    print("Precision: ",precision)
    print("Recall: ",recall)
    print("F1: ",f1)

# %%
# Now makes both classes(weights) balanced so it amy increase in some perfomance
for i in range(4,25):
    model = DecisionTreeClassifier(max_depth=i,class_weight="balanced",random_state=42)
    model.fit(x_train,y_train)
    y_pred = model.predict(x_test)
    recall = recall_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    accuracy = accuracy_score(y_test,y_pred)
    print("\n\nDepth: ",i)
    print("Accuracy: ",accuracy)
    print("Precision: ",precision)
    print("Recall: ",recall)
    print("F1: ",f1)

# %%
model =  DecisionTreeClassifier(class_weight="balanced",random_state=42)

# %%
grid_pram = {
    "max_depth": [6,8,9,10],
    "min_samples_split": [2,5,10,20],
    "min_samples_leaf": [1,2,5,10]
}
scr = {
    "recall": "recall",
    "accuracy": "accuracy"
}

# %%
grid = GridSearchCV(
    model,
    grid_pram,
    scoring=scr,
    refit="recall",
    cv=5
)

# %%
grid.fit(x_train,y_train)

# %%
print(grid.best_params_)

# %%
model = DecisionTreeClassifier(
    max_depth=6,
    min_samples_split=20,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
)

# %%
model.fit(x_train, y_train)

# %%
y_pred = model.predict(x_test)

# %%
y_pred

# %%
y_test

# %%
print("Accuracy: ", accuracy_score(y_test,y_pred))

# %%
print("Precision: ", precision_score(y_test,y_pred))

# %%
print("Recall: ", recall_score(y_test,y_pred))

# %%
print("F1:", f1_score(y_test, y_pred))

# %%
confusion_matrix(y_test, y_pred)

# %%
classification_report(y_test, y_pred)

# %%
dot_data = export_graphviz(
    model,
    out_file=None,
    feature_names=x_train.columns,
    class_names=["Non-Defaulter", "Defaulter"],
    filled=True,
    rounded=True,
    special_characters=True
)

# %%
graph = graphviz.Source(dot_data)
graph.render("loan_default_graph")

# %%

# %%

# %%
Y_training_pred = model.predict(x_train)
Y_testing_pred = model.predict(x_test)

# %%
testing_accuracy = accuracy_score(y_test,Y_testing_pred)
training_accuracy = accuracy_score(y_train,Y_training_pred)
print("Training Accuracy: " , training_accuracy)
print("Testing Accuracy:  " , testing_accuracy)

# %%
