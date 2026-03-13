from PIL import Image, ImageDraw, ImageFont
import os
import numpy as np
import random

def generate_digit_images(output_dir, digit, count=500):
    """
    指定した数字の学習画像を生成
    
    Args:
        output_dir: 保存ディレクトリ
        digit: 数字（0-9の文字列または整数）
        count: 生成数
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Windowsで一般的なフォントパス
    font_paths = [
        'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/times.ttf',
        'C:/Windows/Fonts/cour.ttf',
        'C:/Windows/Fonts/verdana.ttf'
    ]
    
    # 利用可能なフォントのみを使用
    available_fonts = [f for f in font_paths if os.path.exists(f)]
    
    if not available_fonts:
        print("フォントが見つかりません。デフォルトフォントを使用します")
        available_fonts = [None]
    
    digit_str = str(digit)
    labels = []
    
    for i in range(count):
        # ランダムなサイズ（32x32）
        img = Image.new('RGB', (64, 64), color='white')
        draw = ImageDraw.Draw(img)
        
        # ランダムなパラメータ
        font_size = np.random.randint(20, 50)
        rotation = np.random.randint(-15, 15)
        x_offset = np.random.randint(5, 15)
        y_offset = np.random.randint(5, 15)
        
        # ランダムに背景色を変える（わずかなグレースケール変動）
        bg_color = np.random.randint(240, 256)
        img = Image.new('RGB', (64, 64), color=(bg_color, bg_color, bg_color))
        draw = ImageDraw.Draw(img)
        
        # ランダムにテキスト色を変える
        text_color = np.random.randint(0, 50)
        
        try:
            font = ImageFont.truetype(np.random.choice(available_fonts), font_size)
        except:
            font = ImageFont.load_default()
        
        # テキスト描画
        draw.text((x_offset, y_offset), digit_str, fill=(text_color, text_color, text_color), font=font)
        
        # ノイズを追加（わずかに）
        if np.random.random() < 0.3:
            # ランダムノイズ
            pixels = img.load()
            for _ in range(50):
                nx = np.random.randint(0, 64)
                ny = np.random.randint(0, 64)
                noise = np.random.randint(200, 256)
                pixels[nx, ny] = (noise, noise, noise)
        
        # 画像を保存
        filename = f'digit_{digit}_{i:04d}.png'
        filepath = os.path.join(output_dir, filename)
        img.save(filepath)
        labels.append((filename, digit_str))
    
    # ラベルファイルを作成
    labels_path = os.path.join(output_dir, 'labels.txt')
    with open(labels_path, 'w') as f:
        for filename, label in labels:
            f.write(f'{filename}\t{label}\n')
    
    print(f"✓ 数字 '{digit}' の学習データ {count} 枚を生成しました")
    print(f"  保存先: {output_dir}")
    print(f"  ラベルファイル: {labels_path}")

def generate_all_digits(base_dir='./training_data', count_per_digit=500):
    """
    全数字（0-9）の学習データを生成。すべての数字を同じ数生成
    
    Args:
        base_dir: 基本ディレクトリ
        count_per_digit: 各数字あたりの生成数（デフォルト: 500）
    """
    print("=" * 50)
    print("学習データ生成開始")
    print("=" * 50)
    
    # 数字フォルダ名の定義
    folder_names = {
        0: 'zeros',
        1: 'ones',
        2: 'digit_2',
        3: 'digit_3',
        4: 'digit_4',
        5: 'digit_5',
        6: 'digit_6',
        7: 'digit_7',
        8: 'digit_8',
        9: 'digit_9'
    }
    
    # すべての数字（0-9）を同じ数生成
    for digit in range(10):
        output_dir = os.path.join(base_dir, folder_names[digit])
        generate_digit_images(output_dir, str(digit), count_per_digit)
    
    print("=" * 50)
    print("学習データ生成完了！")
    print("=" * 50)
    print(f"\n生成されたデータ構造:")
    print(f"{base_dir}/")
    for digit in range(10):
        print(f"├── {folder_names[digit]}/ ({count_per_digit}枚)")
    print(f"\n総データ数: {count_per_digit * 10} 枚")

if __name__ == '__main__':
    # 学習データを生成
    generate_all_digits(base_dir='./training_data', count_per_digit=500)
    
    print(f"\n次のステップ:")
    print(f"1. このスクリプトを実行: python generate_training_data.py")
    print(f"2. ./training_data/ フォルダに学習データが生成されます")
    print(f"3. ファインチューニングスクリプトを実行してモデルを学習します")