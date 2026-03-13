import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from pathlib import Path

class DigitDataset(Dataset):
    """数字認識用のカスタムデータセット"""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: 学習データのルートディレクトリ
            transform: 画像変換処理
        """
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # 各フォルダからラベルと画像パスを読み込む
        for digit_folder in sorted(os.listdir(root_dir)):
            folder_path = os.path.join(root_dir, digit_folder)
            if not os.path.isdir(folder_path):
                continue
            
            labels_file = os.path.join(folder_path, 'labels.txt')
            if os.path.exists(labels_file):
                with open(labels_file, 'r') as f:
                    for line in f:
                        filename, label = line.strip().split('\t')
                        img_path = os.path.join(folder_path, filename)
                        self.images.append(img_path)
                        self.labels.append(int(label))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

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

def train_model(data_dir='./training_data', epochs=50, batch_size=32, learning_rate=0.001):
    """
    数字認識モデルをファインチューニング
    
    Args:
        data_dir: 学習データディレクトリ
        epochs: エポック数
        batch_size: バッチサイズ
        learning_rate: 学習率
    """
    print("=" * 60)
    print("数字認識モデル学習開始")
    print("=" * 60)
    
    # デバイスの設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用デバイス: {device}")
    
    # データ変換
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # データセット作成
    print(f"\n学習データを読み込み中... ({data_dir})")
    dataset = DigitDataset(data_dir, transform=transform)
    print(f"✓ {len(dataset)} 枚の学習データを読み込みました")
    
    # データローダー
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # モデル作成
    model = SimpleDigitCNN().to(device)
    print(f"\n✓ モデルを作成しました")
    
    # 損失関数と最適化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # 学習
    print(f"\n学習を開始します...")
    print(f"  エポック: {epochs}")
    print(f"  バッチサイズ: {batch_size}")
    print(f"  学習率: {learning_rate}")
    print("-" * 60)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            # フォワードパス
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # バックプロパゲーション
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 統計情報
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = total_loss / len(dataloader)
        
        if (epoch + 1) % 5 == 0:
            print(f"エポック [{epoch+1:3d}/{epochs}] "
                  f"Loss: {avg_loss:.4f} | "
                  f"Accuracy: {accuracy:.2f}%")
        
        scheduler.step()
    
    # モデルを保存
    model_path = './digit_recognition_model.pth'
    torch.save(model.state_dict(), model_path)
    print("-" * 60)
    print(f"✓ 学習完了！モデルを保存しました: {model_path}")
    print("=" * 60)
    
    return model

if __name__ == '__main__':
    # モデルを学習
    train_model(data_dir='./training_data', epochs=50, batch_size=32, learning_rate=0.001)
    
    print("\n次のステップ:")
    print("1. image_check.py を修正して、このモデルを使用するようにします")
    print("2. EasyOCRと組み合わせて、認識精度をさらに向上させます")