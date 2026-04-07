import re
import numpy as np
from datetime import datetime
from xgboost import XGBRegressor
import pandas as pd
import onnxruntime as ort
#Категоризация бренда


class AutoReportExtractor:
    def __init__(self):
        pass

    def categorize_brand(self,car: str) -> str:
        if not car:
            return 'low'

        c = str(car).strip().lower()
        exotic = {
            # EN
            'aston', 'aston martin', 'lamborghini', 'ferrari', 'bugatti',
            'mclaren', 'maserati', 'pagani', 'koenigsegg',
            'rimac', 'zenvo', 'de tomaso', 'dallara',

            # RU
            'астон', 'астон мартин', 'ламборгини', 'феррари',
            'бугатти', 'макларен', 'мазерати', 'пагани',
            'кенигсегг', 'римац', 'зенво'
        }
        premium = {
            # EN
            'bentley', 'rolls-royce', 'rolls royce', 'maybach', 'lotus',

            # RU
            'бентли', 'роллс-ройс', 'роллс ройс', 'майбах', 'лотус'
        }

        middle = {
            # EN
            'lexus', 'infiniti', 'audi', 'acura', 'bmw', 'tesla',
            'land rover', 'land', 'jaguar', 'mercedes-benz', 'mercedes',
            'genesis', 'lucid', 'porsche', 'volvo', 'cadillac',
            'rivian', 'karma', 'alfa', 'alfa romeo',


            'lincoln', 'polestar', 'cupra', 'mini', 'ds', 'saab',

            # RU
            'лексус', 'инфинити', 'ауди', 'акура', 'бмв', 'тесла',
            'ленд ровер', 'лэнд', 'ягуар', 'мерседес-бенц', 'мерседес',
            'дженезис', 'люсид', 'порше', 'вольво', 'кадиллак',
            'ривиан', 'карма', 'альфа', 'альфа ромео',
            'линкольн', 'мини', 'полестар', 'кубра'
        }

        low = {
            # EN
            'toyota', 'honda', 'hyundai', 'kia', 'nissan', 'mazda',
            'mitsubishi', 'subaru', 'suzuki', 'isuzu', 'daihatsu',
            'chevrolet', 'ford', 'volkswagen', 'vw', 'skoda', 'seat',
            'renault', 'peugeot', 'citroen', 'opel', 'fiat',
            'jeep', 'dodge', 'chrysler', 'ram', 'gmc',
            'buick', 'holden',

            # China / EV
            'geely', 'chery', 'haval', 'great wall', 'gwm',
            'byd', 'jac', 'jetour', 'omoda', 'jaecoo',
            'exeed', 'dongfeng', 'lifan', 'faw', 'gac',
            'mg', 'roewe', 'baic', 'wuling', 'nio',
            'xpeng', 'li auto', 'voyah', 'zeekr',

            # Russia
            'lada', 'vaz', 'gaz', 'uaz', 'moskvich', 'tagaz',

            # Korea/old
            'daewoo', 'ssangyong',

            # RU
            'тойота', 'хонدا', 'хьюндай', 'хундай', 'киа', 'ниссан',
            'мазда', 'митсубиси', 'субару', 'сузуки',
            'шевроле', 'форд', 'фольксваген', 'шкода', 'сеат',
            'рено', 'пежо', 'ситроен', 'опель', 'фиат',
            'джип', 'додж', 'крайслер', 'рам',
            'джили', 'чери', 'хавал', 'грейт вол',
            'байд', 'джак', 'омода', 'джейку',
            'эксид', 'донгфенг', 'лифан', 'фав',
            'эмджи', 'уаз', 'газ', 'москвич', 'лада'
        }

        if c in exotic:
            return 'exotic'
        if c in premium:
            return 'premium'
        if c in middle:
            return 'middle'
        if c in low:
            return 'low'

        for x in exotic:
            if x in c:
                return 'exotic'

        for x in premium:
            if x in c:
                return 'premium'

        for x in middle:
            if x in c:
                return 'middle'

        for x in low:
            if x in c:
                return 'low'

        return 'low'

    def categorize_colour(self,color: str) -> str:
        if not color:
            return 'specific'

        c = str(color).strip().lower()


        # BASE (основные/нейтральные)

        base_colors = {
            # EN
            'black', 'white', 'gray', 'grey', 'silver', 'beige',
            'dark gray', 'light gray', 'metallic gray', 'charcoal',
            'pearl white', 'ivory', 'cream',

            # RU
            'черный', 'белый', 'серый', 'серебристый', 'бежевый',
            'темно-серый', 'светло-серый', 'графит', 'слоновая кость',
            'кремовый'
        }

        # COLOUR (основные яркие)

        colour_colors = {
            # EN
            'red', 'blue', 'green', 'yellow', 'orange', 'brown', 'purple',
            'dark blue', 'light blue', 'navy', 'sky blue',
            'dark green', 'light green', 'olive',
            'burgundy', 'maroon', 'wine',
            'turquoise', 'cyan', 'teal',

            # RU
            'красный', 'синий', 'голубой', 'зеленый', 'жёлтый', 'желтый',
            'оранжевый', 'коричневый', 'фиолетовый',
            'темно-синий', 'светло-синий',
            'темно-зеленый', 'светло-зеленый', 'оливковый',
            'бордовый', 'вишневый',
            'бирюзовый', 'лазурный'
        }


        # SPECIFIC (редкие / премиум / нестандартные)

        specific_colors = {
            # EN
            'gold', 'bronze', 'champagne', 'rose gold',
            'pink', 'magenta', 'violet', 'lavender',
            'graphite', 'carbon', 'matte black', 'matte gray',
            'pearl', 'metallic', 'chrome',

            # RU
            'золотой', 'бронзовый', 'шампань', 'розовое золото',
            'розовый', 'пурпурный', 'лавандовый',
            'графитовый', 'карбон', 'матовый черный', 'матовый серый',
            'перламутровый', 'металлик', 'хром'
        }

        # точное совпадение
        if c in base_colors:
            return 'base'
        if c in colour_colors:
            return 'colour'
        if c in specific_colors:
            return 'specific'

        # частичное совпадение (очень важно для реальных данных)
        for b in base_colors:
            if b in c:
                return 'base'

        for col in colour_colors:
            if col in c:
                return 'colour'

        for s in specific_colors:
            if s in c:
                return 'specific'

        return 'specific'


    def extract_hp(self,s):
        
        match = re.search(r'\b\d*\b[.][0][H][P]', s)
        if match:
            return match.group(0) 
        return 0

    def extract_volume(self,s):
        
        match = re.search(r'\d*[.][\d][L]|\d*[.][\d]\s[L]', s)
        if match:
            return match.group(0)  
        return 0

    #Категоризация топлива
    def categorize_fuel(self,fuel: str) -> str:
        if not fuel:
            return 'other'

        f = str(fuel).strip().lower()
        electric = {
            'electric', 'ev', 'electro', 'bev',
            'электро', 'электрический', 'электромобиль'
        }
        hybrid = {
            'hybrid', 'plug-in hybrid', 'plug in hybrid', 'phev',
            'hev', 'mhev', 'mild hybrid',
            'гибрид', 'плагин гибрид', 'plug-in', 'plug in'
        }
        diesel = {
            'diesel', 'tdi', 'dci', 'hdi',
            'дизель', 'дизельный'
        }
        gasoline = {
            'gasoline', 'petrol', 'gas', 'fsi', 'tsi', 'tfsi',
            'бензин', 'бензиновый'
        }

        # exact
        if f in electric:
            return 'Electric'
        if f in hybrid:
            return 'Hybrid'
        if f in diesel:
            return 'Diesel'
        if f in gasoline:
            return 'Gasoline'

        for x in electric:
            if x in f:
                return 'Electric'

        for x in hybrid:
            if x in f:
                return 'Hybrid'

        for x in diesel:
            if x in f:
                return 'Diesel'

        for x in gasoline:
            if x in f:
                return 'Gasoline'
        return 'other'
    def categorize_transmission(self,transmission: str) -> str:
        if not transmission:
            return 'other'

        t = str(transmission).strip().lower()

        automatic = {
            'automatic', 'auto', 'автомат', 'автоматическая',
            'at', '8at', '6at', '9at', '10at',
            'tiptronic', 'zf automatic', 'hydramatic'
        }

        manual = {
            'manual', 'mt', 'механика', 'механическая',
            'stick shift', '5mt', '6mt'
        }

        robot = {
            'robot', 'робот', 'роботизированная',
            'dsg', 'dct', 's tronic', 's-tronic', 'powershift',
            'amt', 'cvt', 'вариатор', 'multitronic', 'e-cvt', 'ecvt'
        }

        if t in automatic:
            return 'auto'
        if t in manual:
            return 'manual'
        if t in robot:
            return 'robot'

        for x in automatic:
            if x in t:
                return 'auto'

        for x in manual:
            if x in t:
                return 'manual'

        for x in robot:
            if x in t:
                return 'robot'

        return 'other'

ae=AutoReportExtractor()
class PricePreprocessor:
    def __init__(self, columns, milage_clip_low=0, milage_clip_high=300000):
        self.columns = columns
        self.milage_clip_low = milage_clip_low
        self.milage_clip_high = milage_clip_high

    def transform(self, user_input: dict) -> pd.DataFrame:
        current_year = datetime.now().year
        year = user_input.get("year")

        if year and 1900 < year <= current_year:
            age = current_year - year
        else:
            age = 0

        brand_cat = ae.categorize_brand(user_input["brand"])
        fuel_cat = ae.categorize_fuel(user_input["fuel_type"])
        transmission_cat = ae.categorize_transmission(user_input["transmission"])
        color_cat = ae.categorize_colour(user_input["color"])

        row = {
            "milage": user_input["mileage_km"] * 0.62,
            "accident": int(user_input["accidents_count"] > 0),
            "horsepower": user_input["horsepower"],
            "age": age,

            "brand_cat_exotic": int(brand_cat == "exotic"),
            "brand_cat_premium": int(brand_cat == "premium"),
            "brand_cat_middle": int(brand_cat == "middle"),
            "brand_cat_low": int(brand_cat == "low"),

            "transmission_auto": int(transmission_cat == "auto"),
            "transmission_manual": int(transmission_cat == "manual"),
            "transmission_robot": int(transmission_cat == "robot"),
            "transmission_other": int(transmission_cat == "other"),

            "ext_col_cat_base": int(color_cat == "base"),
            "ext_col_cat_colour": int(color_cat == "colour"),
            "ext_col_cat_specific": int(color_cat == "specific"),

            "fuel_cat_Diesel": int(fuel_cat == "Diesel"),
            "fuel_cat_Gasoline": int(fuel_cat == "Gasoline"),
            "fuel_cat_Hybrid": int(fuel_cat == "Hybrid"),
            "fuel_cat_Electric": int(fuel_cat == "Electric"),
            "fuel_cat_other": int(fuel_cat == "other"),
        }

        df = pd.DataFrame([row])

        for col in self.columns:
            if col not in df.columns:
                df[col] = 0

        df = df.drop(columns=["price"], errors="ignore")
        df = df[self.columns]

        if "milage" in df.columns:
            df["milage"] = df["milage"].clip(self.milage_clip_low, self.milage_clip_high)

        if "age" in df.columns:
            df["age"] = df["age"].clip(lower=0, upper=30)

        return df


class PriceModel:
    def __init__(self):
        self.model = None
        self.columns = None

    def fit(self, df: pd.DataFrame):
        df = df.copy()

        bool_cols = df.select_dtypes(include="bool").columns.tolist()
        if bool_cols:
            df[bool_cols] = df[bool_cols].astype(int)

        y = np.log1p(df["price"])
        X = df.drop(columns=["price"])

        self.columns = X.columns.tolist()

        self.model = XGBRegressor(n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1)
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame) -> float:
        X = X.drop(columns=["price"], errors="ignore")
        X = X[self.columns]

        pred_log = self.model.predict(X)
        pred= float(np.expm1(pred_log)[0])
        pred = round(pred, -2)
        return pred


class PricePipeline:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

    def predict(self, user_input: dict) -> float:
        X = self.preprocessor.transform(user_input)
        return self.model.predict(X)


#Ограничиваем cpu на уровне интерфейса    
##ONNX модель
class ONNXPriceModel:
    def __init__(self, onnx_path: str, columns: list[str], onnx_columns: list[str]):
        self.columns = columns
        self.onnx_columns = onnx_columns

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, X: pd.DataFrame) -> float:
        X = X.drop(columns=["price"], errors="ignore")
        X = X[self.columns].copy()

        X.columns = self.onnx_columns

        pred_log = self.session.run(
            [self.output_name],
            {self.input_name: X.astype(np.float32).to_numpy()}
        )[0]

        pred = float(np.expm1(pred_log)[0])
        pred = round(pred, -2)
        return pred