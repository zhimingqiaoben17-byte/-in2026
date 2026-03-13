import cv2
import numpy as np
import easyocr
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# EasyOCRの初期化（英語と数字対応）
reader = easyocr.Reader(['en'], gpu=False)

# カスタムCNNモデルの定義
class SimpleDigitCNN(nn.Module):
    """数字認識用の軽いCNNモデル"""
    
    def __init__(self):
        super(SimpleDigitCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)  # 0-9の10クラス
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# カスタムモデルをロード
def load_custom_model(model_path='./digit_recognition_model.pth'):
    """カスタムモデルをロード"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleDigitCNN().to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"✓ カスタムモデルをロード: {model_path}")
        return model, device
    else:
        print(f"⚠ モデルが見つかりません: {model_path}")
        return None, device

# モデルのロード
custom_model, device = load_custom_model()

# 画像変換パイプライン
digit_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def recognize_digit_with_custom_model(image):
    """カスタムモデルで数字を認識"""
    if custom_model is None:
        return None, 0
    
    try:
        # PIL画像に変換
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image
        
        # 画像を変換
        tensor_image = digit_transform(pil_image).unsqueeze(0).to(device)
        
        # 推論
        with torch.no_grad():
            outputs = custom_model(tensor_image)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_digit = str(predicted.item())
        confidence_value = confidence.item()
        
        return predicted_digit, confidence_value
    except Exception as e:
        print(f"カスタムモデル処理エラー: {e}")
        return None, 0

def scoring_rule(recognized_text):
    """
    認識結果に基づいてスコアを計算する
    
    規則:
    - 9 → 1点
    - 2 → 2点
    - 0.5 または 05 → 0.5点
    - 1.5 または 15 → 1.5点
    - 2.5 または 25 → 2.5点
    - その他 → 0点
    """
    if recognized_text is None:
        return 0
    
    # テキストのクリーニング（空白削除）
    text = str(recognized_text).strip()
    
    # スコアリングルール
    scoring_map = {
        '9': 1,
        '2': 2,
        '0.5': 0.5,
        '05': 0.5,
        '1.5': 1.5,
        '15': 1.5,
        '2.5': 2.5,
        '25': 2.5,
    }
    
    # 完全一致でスコア取得
    if text in scoring_map:
        return scoring_map[text]
    
    # パターンマッチング（複数文字の場合など）
    for key, score in scoring_map.items():
        if key in text:
            return score
    
    return 0

def count_pink_circles_with_numbers(image_data, min_radius=120, max_radius=200, 
                                     dp=1, min_dist=170, param1=100, param2=20):
    """
    ピンク色の円を検出して、円内の数字をOCRで認識
    
    Args:
        image_data: 画像（ndarray またはファイルパス）
        min_radius: 最小円半径
        max_radius: 最大円半径
        dp: 画像解像度とアキュムレータ解像度の比
        min_dist: 検出する円の中心間の最小距離
        param1: Cannyエッジ検出の高いしきい値
        param2: 円の中心を判定する累積値のしきい値
    
    Returns:
        円のリスト（数字付き）、検出結果画像
    """
    # 画像を読み込む
    if isinstance(image_data, np.ndarray):
        img = image_data.copy()
    else:
        img = cv2.imread(image_data)
    
    if img is None:
        print("画像が読み込めませんでした")
        return [], None
    
    # HSV色空間に変換
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # ピンク色の範囲を定義（HSV）
    lower_pink1 = np.array([160, 50, 50])
    upper_pink1 = np.array([180, 255, 255])
    lower_pink2 = np.array([0, 50, 50])
    upper_pink2 = np.array([10, 255, 255])
    
    # ピンク色をマスク
    mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
    mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
    pink_mask = cv2.bitwise_or(mask1, mask2)
    
    # ノイズ除去
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pink_mask = cv2.morphologyEx(pink_mask, cv2.MORPH_CLOSE, kernel)
    pink_mask = cv2.morphologyEx(pink_mask, cv2.MORPH_OPEN, kernel)
    
    # ぼかしを入れてノイズを軽減
    blurred = cv2.GaussianBlur(pink_mask, (9, 9), 2)
    
    # Hough円変換でピンク色の円を検出
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 
                               dp=dp, minDist=min_dist,
                               param1=param1, param2=param2,
                               minRadius=min_radius, maxRadius=max_radius)
    
    circle_list = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        
        for i in circles[0, :]:
            center_x = int(i[0])
            center_y = int(i[1])
            radius = int(i[2])
            
            # 円内の領域を抽出
            x1 = max(0, center_x - radius)
            y1 = max(0, center_y - radius)
            x2 = min(img.shape[1], center_x + radius)
            y2 = min(img.shape[0], center_y + radius)
            
            circle_region = img[y1:y2, x1:x2].copy()
            
            # 円の中心から半径80%以内の領域だけを抽出するマスクを作成
            inner_radius = int(radius * 0.8)  # 80%の半径
            h, w = circle_region.shape[:2]
            center_in_region = (radius, radius)  # 抽出した領域内での円の中心
            
            # 円形マスクを作成（中心80%）
            mask_inner = cv2.circle(np.zeros((h, w), dtype=np.uint8), 
                                   center_in_region, inner_radius, 255, -1)
            
            # マスクを適用して中心80%の領域だけを抽出
            circle_region = cv2.bitwise_and(circle_region, circle_region, mask=mask_inner)
            
            # 円内の領域から、ピンク色を除去（数字部分のみを抽出）
            hsv_region = cv2.cvtColor(circle_region, cv2.COLOR_BGR2HSV)
            
            # ピンク色の逆マスク（数字部分）を作成
            mask1 = cv2.inRange(hsv_region, lower_pink1, upper_pink1)
            mask2 = cv2.inRange(hsv_region, lower_pink2, upper_pink2)
            pink_mask_region = cv2.bitwise_or(mask1, mask2)
            
            # ピンク色を除いた部分（数字）を抽出
            number_region = cv2.bitwise_and(circle_region, circle_region, 
                                           mask=cv2.bitwise_not(pink_mask_region))
            
            # EasyOCRとカスタムモデルで数字を認識
            number_text = ""
            confidence = 0
            try:
                # 複数の前処理方法を試す
                best_result = None
                best_confidence = 0
                ocr_result_text = None
                ocr_confidence = 0
                
                # EasyOCR処理
                # 方法1: 数字領域のまま
                results_list = [reader.readtext(number_region)]
                
                # 方法2: グレースケール化
                gray_number = cv2.cvtColor(number_region, cv2.COLOR_BGR2GRAY)
                results_list.append(reader.readtext(gray_number))
                
                # 方法3: コントラスト強調
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray_number)
                results_list.append(reader.readtext(enhanced))
                
                # 方法4: 拡大処理（2倍）
                h, w = gray_number.shape[:2]
                enlarged = cv2.resize(gray_number, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                results_list.append(reader.readtext(enlarged))
                
                # 方法5: 二値化後の拡大
                _, binary = cv2.threshold(gray_number, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                binary_enlarged = cv2.resize(binary, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                results_list.append(reader.readtext(binary_enlarged))
                
                # EasyOCRの結果から最も大きい文字を選ぶ
                for ocr_result in results_list:
                    if ocr_result:
                        max_size = 0
                        largest_text = ""
                        largest_confidence = 0
                        
                        for detection in ocr_result:
                            bbox = detection[0]
                            text = detection[1]
                            conf = detection[2]
                            
                            x_coords = [point[0] for point in bbox]
                            y_coords = [point[1] for point in bbox]
                            width = max(x_coords) - min(x_coords)
                            height = max(y_coords) - min(y_coords)
                            size = width * height
                            
                            if size > max_size:
                                max_size = size
                                largest_text = text
                                largest_confidence = conf
                        
                        # 最も信頼度の高い結果を選ぶ
                        if largest_confidence > ocr_confidence:
                            ocr_confidence = largest_confidence
                            ocr_result_text = largest_text
                
                # カスタムモデルでも認識
                custom_result = None
                custom_confidence = 0
                if custom_model is not None:
                    custom_result, custom_confidence = recognize_digit_with_custom_model(number_region)
                
                # EasyOCRとカスタムモデルの結果を比較して最適なものを選択
                if ocr_result_text and ocr_confidence > best_confidence:
                    best_confidence = ocr_confidence
                    best_result = ocr_result_text
                
                if custom_result and custom_confidence > best_confidence:
                    best_confidence = custom_confidence
                    best_result = custom_result
                
                # 結果がない場合はカスタムモデルの結果を使用
                if not best_result and custom_result:
                    best_result = custom_result
                    best_confidence = custom_confidence
                
                if best_result:
                    number_text = best_result
                    confidence = best_confidence
                    
                    # 「1」に似た文字を「1」に置き換え
                    # l（小文字L）、I（大文字I）、|（パイプ）などを1と認識
                    if number_text in ['l', 'I', '|', 'T', 't', '!', 'i']:
                        number_text = '1'
            except Exception as e:
                print(f"OCR処理エラー: {e}")
            
            circle_list.append({
                'center': (center_x, center_y),
                'radius': radius,
                'number': number_text,
                'confidence': confidence
            })
    
    # 検出結果を画像に描画
    result_img = img.copy()
    for i, circle in enumerate(circle_list):
        center = circle['center']
        radius = circle['radius']
        number = circle['number']
        confidence = circle['confidence']
        
        # 外側の円
        cv2.circle(result_img, center, radius, (0, 255, 0), 2)
        
        # 中心
        cv2.circle(result_img, center, 2, (0, 0, 255), 3)
        
        # 認識した数字をテキストで表示
        text_pos = (center[0] - 20, center[1] - radius - 10)
        cv2.putText(result_img, f"{number} ({confidence:.2f})", 
                   text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 255), 2)
    
    return circle_list, result_img

# テスト用
if __name__ == '__main__':
    # sample1 画像から読み込み
    image_path = 'sample1.jpg'
    
    # ピンク色の円を検出して、数字をOCRで認識
    circles, result_img = count_pink_circles_with_numbers(image_path)
    
    print(f"検出したピンク色の円の個数: {len(circles)}")
    print("-" * 50)
    
    total_score = 0  # 総スコア
    
    for i, circle in enumerate(circles, 1):
        recognized_number = circle['number']
        score = scoring_rule(recognized_number)
        total_score += score
        
        print(f"円 {i}:")
        print(f"  中心: {circle['center']}")
        print(f"  半径: {circle['radius']}")
        print(f"  認識された数字: {recognized_number}")
        print(f"  信頼度: {circle['confidence']:.3f}")
        print(f"  スコア: {score}点")
        print()
    
    print("-" * 50)
    print(f"総スコア: {total_score}点")
    print("-" * 50)
    
    # 検出結果画像を保存
    if result_img is not None:
        cv2.imwrite('numbers_detected.jpg', result_img)
        print("検出結果を numbers_detected.jpg に保存しました")