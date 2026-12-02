import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("student-mat-cleaned dataset.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)
features = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "pstatus",
    "medu",
    "fedu",
    "mjob",
    "fjob",
    "reason",
    "guardian",

    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "absences",
    "g1",
    "g2"
]

target = "g3"
X = data[features]
y = data[target]
categorical_features = [

    "school",
    "sex",
    "address",
    "famsize",
    "pstatus",
    "mjob",
    "fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher"
]


numeric_features = [

    "age",
    "medu",
    "fedu",
    "traveltime",
    "studytime",
    "failures",
    "absences",
    "g1",
    "g2"
]


preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )

    ],

    remainder="passthrough"
)



model = RandomForestRegressor(

    n_estimators=200,

    random_state=42,

    max_depth=10
)



pipeline = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",
            model
        )

    ]

)



X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42
)



print("Training model...")

pipeline.fit(
    X_train,
    y_train
)



predictions = pipeline.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)


print("--------------------------------")
print("Model Training Completed")
print("--------------------------------")

print("Mean Absolute Error:", round(mae, 2))

print("R2 Score:", round(r2, 2))


joblib.dump(
    pipeline,
    "grade_model.pkl"
)

print("--------------------------------")
print("grade_model.pkl created successfully!")
print("--------------------------------")