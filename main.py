import cv2
import numpy as np
import easyocr
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import Label
import os
import winsound

# EasyOCRの初期化（英語と数字対応）
reader = easyocr.Reader(['en'], gpu=False)

# 10クラス構成（カスタムモデルは0-9のみ）
IDX_TO_LABEL = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
}
NUM_CLASSES = len(IDX_TO_LABEL)  # 10

# EasyOCRがこれらを返した場合、カスタムモデルより必ず優先する
DECIMAL_PRIORITY = {'05', '0.5', '15', '1.5', '25', '2.5'}


class SimpleDigitCNN(nn.Module):
    """数字認識用の軽いCNNモデル"""

    def __init__(self, num_classes=NUM_CLASSES):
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
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def load_custom_model(model_path='./digit_recognition_model.pth'):
    """カスタムモデルをロード（クラス数を.pthから自動判定）"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)

        # 保存済みモデルのクラス数を自動判定
        saved_num_classes = state_dict['classifier.3.weight'].shape[0]
        print(f"✓ チェックポイントのクラス数: {saved_num_classes}")

        model = SimpleDigitCNN(num_classes=saved_num_classes).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"✓ カスタムモデルをロード: {model_path}")
        return model, device
    else:
        print(f"⚠ モデルが見つかりません: {model_path}")
        return None, device


# モデル・デバイス・変換パイプラインの定義
custom_model, device = load_custom_model()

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
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image

        tensor_image = digit_transform(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = custom_model(tensor_image)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_digit = IDX_TO_LABEL.get(predicted.item(), str(predicted.item()))
        confidence_value = confidence.item()

        return predicted_digit, confidence_value
    except Exception as e:
        print(f"カスタムモデル処理エラー: {e}")
        return None, 0


def scoring_rule(recognized_text):
    """
    認識結果に基づいてスコアを計算する

    規則:
    - 1, 9    → 1点
    - 2, 8    → 2点
    - 0.5, 05 → 0.5点
    - 1.5, 15 → 1.5点
    - 2.5, 25 → 2.5点
    - その他  → 0点
    """
    if recognized_text is None:
        return 0

    text = str(recognized_text).strip()

    scoring_map = {
        '0':   0,
        '1':   1,
        '8':   2,
        '9':   1,
        '2':   2,
        '0.5': 0.5,
        '05':  0.5,
        '1.5': 1.5,
        '15':  1.5,
        '2.5': 2.5,
        '25':  2.5,
    }

    if text in scoring_map:
        return scoring_map[text]

    for key, score in scoring_map.items():
        if key in text:
            return score

    return 0


def get_best_ocr_result(number_region):
    """
    EasyOCRを通常画像・グレースケール・2値化反転の3パターンで実行し、
    最も信頼度の高い結果を返す。
    """
    #2値化 + 白黒反転画像を生成
    gray = cv2.cvtColor(number_region, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(binary)
    inverted_bgr = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)

    # 3パターンで試す
    inputs = [
        number_region,       # 通常
        gray,                # グレースケール
        inverted_bgr,        # 2値化反転
    ]

    ocr_result_text = None
    ocr_confidence  = 0

    for img_input in inputs:
        try:
            ocr_results = reader.readtext(img_input)
        except Exception:
            continue

        for detection in ocr_results:
            bbox, text, conf = detection
            x_coords = [p[0] for p in bbox]
            y_coords = [p[1] for p in bbox]
            size = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))

            if size > 0 and conf > ocr_confidence:
                ocr_confidence  = conf
                ocr_result_text = text

    return ocr_result_text, ocr_confidence


def select_best_result(ocr_text, ocr_conf, custom_text, custom_conf):
    """
    EasyOCRとカスタムモデルの結果を統合し、最終的な認識結果を返す。

    優先ルール:
    1. EasyOCRが小数（05/0.5/15/1.5/25/2.5）を返した場合 → 必ずEasyOCRを優先
    2. カスタムモデルが 3〜7 を返した場合              → EasyOCRを優先
    3. それ以外                                        → 信頼度が高い方を採用
    """
    # ルール1: EasyOCRが小数を返した場合は無条件で優先
    if ocr_text in DECIMAL_PRIORITY:
        return ocr_text, ocr_conf

    # ルール2: カスタムモデルが3〜7の場合はEasyOCRを優先
    if custom_text in ['3', '4', '5', '6', '7']:
        if ocr_text:
            return ocr_text, ocr_conf
        return custom_text, custom_conf

    # ルール3: 信頼度が高い方を採用
    best_text = None
    best_conf = 0

    if ocr_text and ocr_conf > best_conf:
        best_text = ocr_text
        best_conf = ocr_conf

    if custom_text and custom_conf > best_conf:
        best_text = custom_text
        best_conf = custom_conf

    if not best_text and custom_text:
        best_text = custom_text
        best_conf = custom_conf

    return best_text, best_conf


def normalize_text(text):
    """
    OCR結果を正規化する（類似文字の置換）
    ※ 小数ラベルはこの関数を通さず別処理する
    """
    if text is None:
        return ""

    if text in ['l', 'I', '|', 'T', 't', '!', 'i', '9', '0']:
        return '1'

    decimal_map = {'05': '0.5', '15': '1.5', '25': '2.5', '8': '2'}
    return decimal_map.get(text, text)


def count_pink_circles_with_numbers(image_data, min_radius=15, max_radius=40,
                                    dp=1, min_dist=15, param1=92, param2=18):
    """
    ピンク色の円を検出して、円内の数字をOCRで認識
    """
    if isinstance(image_data, np.ndarray):
        img = image_data.copy()
    else:
        img = cv2.imread(image_data)

    if img is None:
        return [], None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_pink1 = np.array([150, 40, 40])
    upper_pink1 = np.array([180, 255, 255])
    lower_pink2 = np.array([0, 40, 40])
    upper_pink2 = np.array([15, 255, 255])

    mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
    mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
    pink_mask = cv2.bitwise_or(mask1, mask2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pink_mask = cv2.morphologyEx(pink_mask, cv2.MORPH_CLOSE, kernel)
    pink_mask = cv2.morphologyEx(pink_mask, cv2.MORPH_OPEN, kernel)

    blurred = cv2.GaussianBlur(pink_mask, (9, 9), 1.5)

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
            radius   = int(i[2])

            x1 = max(0, center_x - radius)
            y1 = max(0, center_y - radius)
            x2 = min(img.shape[1], center_x + radius)
            y2 = min(img.shape[0], center_y + radius)

            circle_region = img[y1:y2, x1:x2].copy()

            inner_radius     = int(radius * 1.0)
            h, w             = circle_region.shape[:2]
            center_in_region = (radius, radius)

            mask_inner = cv2.circle(
                np.zeros((h, w), dtype=np.uint8),
                center_in_region, inner_radius, 255, -1
            )
            circle_region = cv2.bitwise_and(circle_region, circle_region, mask=mask_inner)

            hsv_region = cv2.cvtColor(circle_region, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv_region, lower_pink1, upper_pink1)
            mask2 = cv2.inRange(hsv_region, lower_pink2, upper_pink2)
            pink_mask_region = cv2.bitwise_or(mask1, mask2)

            number_region = cv2.bitwise_and(
                circle_region, circle_region,
                mask=cv2.bitwise_not(pink_mask_region)
            )

            number_text = ""
            confidence  = 0
            try:
                # EasyOCRで認識（通常・グレースケール・2値化反転の3パターン）
                ocr_text, ocr_conf = get_best_ocr_result(number_region)

                # カスタムモデルで認識
                custom_text, custom_conf = None, 0
                if custom_model is not None:
                    custom_text, custom_conf = recognize_digit_with_custom_model(number_region)

                # 優先ルールに従って最終結果を決定
                best_text, best_conf = select_best_result(
                    ocr_text, ocr_conf, custom_text, custom_conf
                )

                if best_text:
                    # 小数はnormalize_textを通さず表記統一だけ行う
                    if best_text in DECIMAL_PRIORITY:
                        decimal_map = {'05': '0.5', '15': '1.5', '25': '2.5'}
                        number_text = decimal_map.get(best_text, best_text)
                    else:
                        number_text = normalize_text(best_text)
                    confidence = best_conf

            except Exception as e:
                print(f"OCRエラー: {e}")

            circle_list.append({
                'center':     (center_x, center_y),
                'radius':     radius,
                'number':     number_text,
                'confidence': confidence
            })

    # 検出結果を画像に描画
    result_img = img.copy()
    for circle in circle_list:
        center = circle['center']
        radius = circle['radius']
        number = circle['number']

        cv2.circle(result_img, center, radius, (0, 255, 0), 2)
        cv2.circle(result_img, center, 2, (0, 0, 255), 3)

        text_pos = (center[0] - 30, center[1] - radius - 10)
        cv2.putText(result_img, f"{number}",
                    text_pos, cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 255), 2)

    return circle_list, result_img


def main():
    cap = cv2.VideoCapture(0)
    cap.set(4, 480)

    root = tk.Tk()
    root.title('ピンク色の円検出 - リアルタイムスコアリング')
    root.geometry('800x700')

    video_label = Label(root, bg='black')
    video_label.pack(padx=5, pady=5, fill="both", expand=True)

    info_frame = tk.Frame(root, bg='lightgray', height=150)
    info_frame.pack(fill='x', padx=5, pady=5)

    info_text = tk.Text(info_frame, height=8, width=80, font=('Courier', 10))
    info_text.pack(fill='both', expand=True, padx=5, pady=5)

    total_score      = 0
    detected_circles = []

    def update_frame():
        nonlocal total_score, detected_circles

        ret, frame = cap.read()
        if ret:
            circles, result_img = count_pink_circles_with_numbers(frame)

            if result_img is not None:
                frame_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            img   = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(img)

            video_label.config(image=photo)
            video_label.image = photo

            detected_circles = circles
            info_text.config(state='normal')
            info_text.delete(1.0, tk.END)

            info_text.insert(tk.END, f"検出した円の個数: {len(circles)}\n")
            info_text.insert(tk.END, "-" * 80 + "\n")

            total_score = 0
            for circle in circles:
                recognized_number = circle['number']
                score = scoring_rule(recognized_number)
                total_score += score

            info_text.insert(tk.END, "-" * 80 + "\n")
            info_text.insert(tk.END, f"合計点数: {total_score}点\n")
            if total_score >= 30:
                info_text.insert(tk.END, "お皿が交換できます！おめでとう！\n")
                winsound.Beep(1000, 1000)
            else:
                info_text.insert(tk.END, f"あと{30 - total_score}点で交換できます！\n")
            info_text.config(state='disabled')

        root.after(300, update_frame)

    def on_closing():
        cap.release()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    update_frame()
    root.mainloop()


if __name__ == '__main__':
    main()