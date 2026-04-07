import re
import pandas as pd
from pathlib import Path
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

from model_utils import AutoReportExtractor 


ae=AutoReportExtractor()

df=pd.read_csv(r"C:\Users\User\my\mag\ai_web\project\data\used_cars.csv")


df['price']=df["price"].str.replace('$', '', regex=False)
df['price'] = df['price'].str.replace(',', '').astype(float)
df['milage']=df['milage'].str.replace('mi.', '', regex=False)
df['milage']=df['milage'].str.replace(',', '').astype(float)
#Преведем пробег в км

#Категоризируем авто по бренду

df['brand_cat'] = df['brand'].apply(ae.categorize_brand)
df['brand_cat1'] = df['brand_cat'].apply(ae.categorize_brand)
df = pd.get_dummies(df, columns=['brand_cat'])
df['transmission'] = np.where(df['transmission'].str.contains('Shift', case=False), 'robot', df['transmission'])
df['transmission'] = np.where(df['transmission'].str.contains('auto|a/t|at|cvt', case=False), 'auto', df['transmission'])
df['transmission'] = np.where(df['transmission'].str.contains('manual|m/t|mt', case=False), 'manual', df['transmission'])
df['transmission'] = df['transmission'].apply(lambda x: x if x in ['manual', 'auto', 'robot'] else 'other')
df = pd.get_dummies(df, columns=['transmission'])

#Работа с цветом
df['ext_col'] = np.where(df['ext_col'].str.contains('red', case=False), 'red', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('black', case=False), 'black', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('green', case=False), 'green', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('white', case=False), 'white', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('brown', case=False), 'brown', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('orange', case=False), 'orange', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('blue', case=False), 'blue', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('gray|grey', case=False), 'gray', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('silver', case=False), 'blue', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('yellow', case=False), 'yellow', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('purple', case=False), 'purple', df['ext_col'])
df['ext_col'] = np.where(df['ext_col'].str.contains('biege|beige', case=False), 'biege', df['ext_col'])


df['ext_col_cat'] = df['ext_col'].apply(ae.categorize_colour)
df = pd.get_dummies(df, columns=['ext_col_cat'])

df['fuel_type']=df['fuel_type'].fillna('electro')



    
#Аварии
df['accident'] = np.where(
    df['accident'].str.contains('At least 1 accident or damage reported', case=False, na=False),
    1,
    0
)


df['fuel_cat']=df['fuel_type'].apply(ae.categorize_fuel)
df = pd.get_dummies(df, columns=['fuel_cat'])



df['hp'] = df['engine'].apply(ae.extract_hp)

df['litres']= df['engine'].apply(ae.extract_volume)


df['hp'] = df['hp'].str.replace('HP', '', regex=False)
df['hp'] = df['hp'].str.replace('.0', '', regex=False)


df['litres']= df['litres'].str.replace('L', '', regex=False)



df['hp'].fillna(0, inplace=True)
df['litres'].fillna(0, inplace=True)
df['hp'].astype(int)
df['hp'] = pd.to_numeric(df['hp'], errors='coerce')
df['litres'] = pd.to_numeric(df['litres'], errors='coerce')
df['hp']=df['hp'].astype(float)


# Вычисление среднего значения для столбца 'HP'


df2 = df[df['hp'] != 0]
df3 = df2[df['litres'] != 0]
df3['pow']=df3['hp']/df3['litres']

#теперь мы знаем среднюю мощность с каждого литра , она составляет 92.4, посчитаем мощность для всех авто исходя из этого значения
df.loc[df['hp'] == 0, 'hp'] = df['litres'] * 92.4

# автомобили у которых не найдены лошадиные силы, получат среднюю мощность в зависимости от категории бренда
zero_hp_rows = df.loc[df['hp'] == 0]

df4=df[df['hp'] != 0]
#Найдем среднее значение мощности для каждой категории авто
cat1_hp = df4[df4['brand_cat1'] == 'low']
average_hp1 = cat1_hp['hp'].mean()
cat2_hp = df4[df4['brand_cat1'] == 'medium']
average_hp2 = cat2_hp['hp'].mean()
cat3_hp = df4[df4['brand_cat1'] == 'premium']
average_hp3 = cat3_hp['hp'].mean()
df.loc[(df['hp'] == 0) & (df['brand_cat1'] == 'low'), 'hp'] = average_hp1
df.loc[(df['hp'] == 0) & (df['brand_cat1'] == 'medium'), 'hp'] = average_hp2
df.loc[(df['hp'] == 0) & (df['brand_cat1'] == 'premium'), 'hp'] = average_hp3
df['age']=2024-df['model_year']
bool_cols = df.select_dtypes(include='object').columns

for col in bool_cols:
    if df[col].astype(str).str.lower().isin(['true','false']).all():
        df[col] = (df[col].astype(str).str.lower() == 'true').astype(int)

for col in df.columns:
    if df[col].dtype == 'object':
        vals = df[col].dropna().astype(str).str.lower().unique()
        if set(vals).issubset({'true', 'false'}):
            df[col] = (df[col].astype(str).str.lower() == 'true').astype(int)
df=df.drop(columns=['brand','model','int_col','ext_col','engine','fuel_type','clean_title','brand_cat1','litres','model_year'])

lower = df['milage'].quantile(0.01)
upper = df['milage'].quantile(0.99)

df = df[(df['milage'] >= lower) & (df['milage'] <= upper)]

df = df[df['age'] < 30]
# age


df = df[
    (df['price'] > df['price'].quantile(0.01)) &
    (df['price'] < df['price'].quantile(0.99))
]

df.to_csv(r'C:\Users\User\my\mag\ai_web\project\train\model_dataset.csv')
