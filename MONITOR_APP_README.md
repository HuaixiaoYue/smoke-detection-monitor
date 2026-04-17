# 吸烟行为监控软件（PyQt5版）使用说明

本软件基于 `ultralytics + opencv + PyQt5`，支持图片、视频、摄像头输入，并提供实时检测与违规截图告警。

## 1. 环境准备（conda）

建议先激活你的项目环境：

```bash
conda activate smoke-yolo
```

安装项目依赖：

```bash
pip install -r requirements_monitor.txt
```

## 2. 启动方式

```bash
python run_monitor.py
```

## 3. 功能说明

- 数据采集
  - 支持 `摄像头`、`视频文件`、`图片` 三种输入类型。
- 实时检测显示
  - 主界面实时展示检测框、类别、置信度、FPS、检测数量。
- 违规预警与截图存储
  - 规则默认检测 `smoking` 类，支持置信度阈值、连续命中帧、冷却时间。
  - 触发后执行声音提示，并保存原图和标注图，同时写入事件日志。

## 4. 输出文件

- 默认输出目录：`outputs/events`
- 截图目录：`outputs/events/YYYYMMDD/`
- 事件日志：`outputs/events/events.jsonl`

## 5. 配置项

配置文件路径：`app/config/default.yaml`

- `model_path`：模型权重路径（`.pt`）
- `device`：推理设备（如 `0` / `cpu`）
- `camera_index`：摄像头索引
- `conf_threshold`：置信度阈值
- `consecutive_frames`：连续命中帧数
- `cooldown_seconds`：告警冷却秒数
- `output_dir`：截图与日志输出目录

## 6. 快速自检

安装后可运行以下命令确认核心依赖：

```bash
python -c "import PyQt5,cv2,numpy,ultralytics; print('ok')"
```

