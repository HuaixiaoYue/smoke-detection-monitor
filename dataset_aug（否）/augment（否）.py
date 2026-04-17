# augment.py
# 数据增强脚本，针对吸烟检测数据集进行多种增强操作，包括翻转、亮度调整、对比度调整、添加噪声、旋转、HSV扰动和模糊等。
import cv2
import numpy as np
import os
import random
import shutil
from pathlib import Path

class SmokingDataAugmentor:
    def __init__(self, input_dir, output_dir):
        """
        input_dir:  原始数据目录
        output_dir: 增强后输出目录
        
        目录结构：
        input_dir/
          ├── images/train/
          └── labels/train/
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # 创建输出目录
        (self.output_dir / 'images' / 'train').mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    
    def load_yolo_label(self, label_path):
        """读取YOLO格式标签"""
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    line = line.strip()
                    if line:
                        parts = line.split()
                        labels.append([int(parts[0])] + 
                                     [float(x) for x in parts[1:]])
        return labels
    
    def save_yolo_label(self, labels, save_path):
        """保存YOLO格式标签"""
        with open(save_path, 'w') as f:
            for label in labels:
                line = f"{label[0]} " + \
                       " ".join([f"{x:.6f}" for x in label[1:]])
                f.write(line + '\n')
    
    # ==================== 各种增强方法 ====================
    
    def flip_horizontal(self, image, labels):
        """水平翻转"""
        h, w = image.shape[:2]
        flipped = cv2.flip(image, 1)
        
        new_labels = []
        for label in labels:
            cls, cx, cy, bw, bh = label
            # x坐标镜像翻转
            new_cx = 1.0 - cx
            new_labels.append([cls, new_cx, cy, bw, bh])
        
        return flipped, new_labels
    
    def adjust_brightness(self, image, labels, factor=None):
        """亮度调整"""
        if factor is None:
            factor = random.uniform(0.5, 1.5)
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return result, labels  # 标签不变
    
    def adjust_contrast(self, image, labels, alpha=None):
        """对比度调整"""
        if alpha is None:
            alpha = random.uniform(0.7, 1.3)
        
        result = np.clip(image * alpha, 0, 255).astype(np.uint8)
        return result, labels
    
    def add_gaussian_noise(self, image, labels, std=None):
        """添加高斯噪声"""
        if std is None:
            std = random.uniform(5, 20)
        
        noise = np.random.normal(0, std, image.shape).astype(np.float32)
        result = np.clip(image.astype(np.float32) + noise, 0, 255)
        result = result.astype(np.uint8)
        
        return result, labels
    
    def random_rotate(self, image, labels, angle=None):
        """小角度旋转（-15到15度）"""
        if angle is None:
            angle = random.uniform(-15, 15)
        
        h, w = image.shape[:2]
        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h),
                                  borderMode=cv2.BORDER_REFLECT)
        
        new_labels = []
        for label in labels:
            cls, cx, cy, bw, bh = label
            
            # 将归一化坐标转为像素坐标
            px, py = cx * w, cy * h
            
            # 旋转坐标点
            point = np.array([[[px, py]]], dtype=np.float32)
            rotated_point = cv2.transform(point, M)[0][0]
            
            # 转回归一化坐标
            new_cx = rotated_point[0] / w
            new_cy = rotated_point[1] / h
            
            # 过滤掉旋转后超出边界的框
            if 0 < new_cx < 1 and 0 < new_cy < 1:
                new_labels.append([cls, new_cx, new_cy, bw, bh])
        
        return rotated, new_labels
    
    def random_hsv(self, image, labels):
        """HSV颜色空间随机扰动"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        
        # H: 色调 ±10
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.uniform(-10, 10), 0, 179)
        # S: 饱和度 ×0.8~1.2
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2), 0, 255)
        # V: 明度 ×0.7~1.3
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.7, 1.3), 0, 255)
        
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result, labels
    
    def random_blur(self, image, labels):
        """随机模糊（模拟运动/失焦）"""
        kernel_size = random.choice([3, 5])
        result = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return result, labels
    
    # ==================== 主流程 ====================
    
    def augment_dataset(self, augment_times=3):
        """
        对整个数据集进行增强
        augment_times: 每张图片生成几个增强版本
        """
        img_dir = self.input_dir / 'images' / 'train'
        lbl_dir = self.input_dir / 'labels' / 'train'
        
        img_out_dir = self.output_dir / 'images' / 'train'
        lbl_out_dir = self.output_dir / 'labels' / 'train'
        
        # 获取所有图片
        img_files = list(img_dir.glob('*.jpg')) + \
                    list(img_dir.glob('*.png')) + \
                    list(img_dir.glob('*.jpeg'))
        
        print(f"找到原始图片：{len(img_files)} 张")
        
        # 先复制原始数据
        for img_path in img_files:
            lbl_path = lbl_dir / (img_path.stem + '.txt')
            shutil.copy(img_path, img_out_dir / img_path.name)
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_out_dir / lbl_path.name)
        
        print(f"原始数据已复制")
        
        # 定义增强组合
        # 每个元素是 (增强方法列表, 后缀名)
        augment_pipelines = [
            # 组合1：翻转 + 亮度
            ([self.flip_horizontal, self.adjust_brightness], 'flip_bright'),
            # 组合2：HSV扰动 + 噪声
            ([self.random_hsv, self.add_gaussian_noise], 'hsv_noise'),
            # 组合3：对比度 + 模糊
            ([self.adjust_contrast, self.random_blur], 'contrast_blur'),
            # 组合4：旋转 + HSV
            ([self.random_rotate, self.random_hsv], 'rotate_hsv'),
            # 组合5：翻转 + 对比度 + 噪声
            ([self.flip_horizontal, self.adjust_contrast, 
              self.add_gaussian_noise], 'flip_contrast_noise'),
        ]
        
        total_generated = 0
        
        for img_path in img_files:
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"⚠️  无法读取：{img_path.name}")
                continue
            
            lbl_path = lbl_dir / (img_path.stem + '.txt')
            labels = self.load_yolo_label(str(lbl_path))
            
            if not labels:
                print(f"⚠️  无标签：{img_path.name}，跳过")
                continue
            
            # 对每个pipeline生成增强图片
            for pipeline, suffix in augment_pipelines[:augment_times]:
                aug_img = image.copy()
                aug_labels = [l.copy() for l in labels]
                
                # 依次应用增强
                for aug_func in pipeline:
                    aug_img, aug_labels = aug_func(aug_img, aug_labels)
                
                if not aug_labels:
                    continue
                
                # 保存
                save_name = f"{img_path.stem}_{suffix}{img_path.suffix}"
                cv2.imwrite(str(img_out_dir / save_name), aug_img)
                self.save_yolo_label(
                    aug_labels,
                    str(lbl_out_dir / f"{img_path.stem}_{suffix}.txt")
                )
                total_generated += 1
        
        total = len(img_files) + total_generated
        print(f"\n✅ 增强完成！")
        print(f"   原始图片：{len(img_files)} 张")
        print(f"   新增图片：{total_generated} 张")
        print(f"   总计：    {total} 张")


# ==================== 运行 ====================
if __name__ == '__main__':
    augmentor = SmokingDataAugmentor(
        input_dir='./dataset',      # 原始数据集路径
        output_dir='./dataset_aug'  # 增强后的输出路径
    )
    
    # augment_times=3 表示用前3个pipeline
    # 446张 × 3 = 1338张新增，总计1784张
    augmentor.augment_dataset(augment_times=3)
