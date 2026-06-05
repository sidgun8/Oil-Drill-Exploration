import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer


df = pd.read_csv(
    r"C:\Users\harsh\ROGII Kaggle Challenge\Oil-Drill-Exploration\unzipped_data\train\0a57a29c__horizontal_well.csv")
# currently doing it only for horizontal wells, not typewells yet
# df1_tyw = pd.read_csv(r"C:\Users\harsh\ROGII Kaggle Challenge\Oil-Drill-Exploration\unzipped_data\train\0a57a29c__typewell.csv")


def prepare_data(df):
    tvt_correct = df['TVT']
    hoz = df.drop('TVT', axis=1)
    return tvt_correct, hoz


column_drop = FunctionTransformer(
    lambda X: X.drop(
        ['ANCC', 'ASTNU', 'ASTNL', 'EGFDU', 'EGFDL', 'BUDA'],
        axis=1,
        errors='ignore'
    )
)

gr_imputer = ColumnTransformer(
    transformers=[
        ('gr_mode', SimpleImputer(strategy='most_frequent'), ['GR'])
    ],
    remainder='passthrough'
)

tvt_correct, hoz = prepare_data(df)


model = XGBRegressor(random_state=42)


single_file_model = Pipeline(steps=[
    ('column_drop', column_drop),
    ('gr_imputer', gr_imputer),
    ('model', model)
])

single_file_model.fit(hoz, tvt_correct)

test1 = pd.read_csv(
    r'C:\Users\harsh\ROGII Kaggle Challenge\Oil-Drill-Exploration\unzipped_data\test\00bbac68__horizontal_well.csv')

preds1 = single_file_model.predict(test1)


# Save test predictions to file
output = pd.DataFrame({'Id': test1.index,
                       'TVT Predicted': preds1})
output.to_csv('submission.csv', index=False)
