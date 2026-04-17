import cv2
from ultralytics import YOLO

# 1. 加载你训练好的模型
# 请检查路径是否正确，如果训练了多次，可能是 runs/detect/train2/weights/best.pt
model_path = 'runs/detect/train/weights/best.pt' 
model = YOLO(model_path)

# 2. 打开摄像头 (0 是默认摄像头)
cap = cv2.VideoCapture(0)

# 检查摄像头是否打开
if not cap.isOpened():
    print("错误：无法打开摄像头！")
    exit()

print("正在启动实时检测... 按 'q' 键退出预览")

while True:
    # 读取一帧画面
    ret, frame = cap.read()
    if not ret:
        break

    # 3. 运行 YOLOv8 推理
    # conf=0.5 表示只显示置信度大于 50% 的目标
    # device=0 使用你的 3070 显卡
    results = model.predict(source=frame, conf=0.5, device=0, show=False)

    # 4. 获取渲染后的画面
    # results[0].plot() 会返回一个带有检测框和标签的 numpy 数组
    annotated_frame = results[0].plot()

    # 5. 显示结果
    cv2.imshow("YOLOv8 Smoke Detection - Realtime", annotated_frame)

    # 按 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
