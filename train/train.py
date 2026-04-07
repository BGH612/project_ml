import joblib
import pandas as pd
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
import numpy as np
from model_utils import PriceModel

df = pd.read_csv("model_dataset.csv")
df = df.rename(columns={"hp": "horsepower"})
# 1. обучаем как обычно
model = PriceModel()
model.fit(df)

# 2. готовим X так же, как при fit
df_train = df.copy()

bool_cols = df_train.select_dtypes(include="bool").columns.tolist()
if bool_cols:
    df_train[bool_cols] = df_train[bool_cols].astype(int)

X = df_train.drop(columns=["price"])

# 3. делаем технические имена для ONNX
original_columns = X.columns.tolist()
onnx_columns = [f"f{i}" for i in range(len(original_columns))]

X_onnx = X.copy()
X_onnx.columns = onnx_columns

# 4. Переобучаем отдельную xgboost-модель 

from xgboost import XGBRegressor

y = np.log1p(df_train["price"])

xgb_onnx = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)
xgb_onnx.fit(X_onnx, y)

# 5. экспорт в ONNX
initial_types = [("input", FloatTensorType([None, X_onnx.shape[1]]))]

onnx_model = convert_xgboost(
    xgb_onnx,
    initial_types=initial_types
)

with open("price_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

# 6. сохраняем metadata
meta = {
    "columns": original_columns,          
    "onnx_columns": onnx_columns,         
}

joblib.dump(meta, "price_model_meta.pkl")

print("saved: price_model.onnx + price_model_meta.pkl")

