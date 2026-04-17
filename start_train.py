# start_train.py 该文件用于启动训练

from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8s.pt')

    model.train(
        data='D:/graduated_design/code/data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=0,
                       
        project='D:/graduated_design/code/runs', # 结果保存位置
        name='smoking_v4'                        # 本次训练的名字
    )
