import easyocr
import cv2
import numpy as np

reader = easyocr.Reader(['ja', 'en'])  # 初期化は一度だけ

def image_rec(image_data):
    if isinstance(image_data, np.ndarray):
        # ndarrayの場合（ウェブカメラから）
        image_data = cv2.cvtColor(image_data, cv2.COLOR_BGR2RGB)
        result = reader.readtext(image_data)
    else:
        # ファイルパスの場合
        result = reader.readtext(image_data)
    
    # 結果テキストを結合
    text = '\n'.join([detection[1] for detection in result])
    return text