智慧航拍洪涝灾害分割数据集-无人机拍摄洪涝地物分割数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/496caef2fea34560a25f7968f571f4d3.png)

大疆M350RTK无人机采集数据，512*512尺寸，共12000余张图像，共800MB数据量
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9627f7a0c3354cbc9c6b5f162327e975.png)

# 用于语义分割标签值，包含6类分割标签![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f575df8a7e2548b7a4dac8488f7226af.png)


1 | water | 水体 | 128,0,128
2 | building | 建筑 | 128,128,0
3 | building_flooded | 被淹没建筑 | 0,0,128
4 | road | 道路 | 128,0,0
5 | road_flooded | 被淹没道路 | 0,128,0
6 | background | 背景 | 0,0,0

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/de1826b3e84d4c7b80e58343f47384bd.png)
# 无人机拍摄洪涝地物语义分割数据集
## 数据集基础信息表
|项目|参数|
| ---- | ---- |
|数据集名称|无人机拍摄洪涝地物分割数据集|
|采集设备|大疆M350RTK无人机|
|图像总量|12000+张|
|图像分辨率|512 × 512|
|数据集大小|800MB|
|任务类型|语义分割、洪涝灾害应急遥感分析、受灾区域提取|
|类别总数|6类|

## 分割类别标签对照表
|序号|英文标签|中文标签|分割掩码RGB颜色值|
|---|---|---|---|
|1|water|水体|(128, 0, 128)|
|2|building|建筑|(128, 128, 0)|
|3|building_flooded|被淹没建筑|(0, 0, 128)|
|4|road|道路|(128, 0, 0)|
|5|road_flooded|被淹没道路|(0, 128, 0)|
|6|background|背景|(0, 0, 0)|

## 关键词
洪涝灾害、无人机遥感、洪水语义分割、受灾建筑道路提取、M350RTK航拍、灾情评估、灾后测绘、地物分类、灾害应急监测

## 应用场景
1. **洪涝灾害应急监测**：航拍图像自动分割出水体、被淹道路、被淹楼房，快速圈定受灾范围
2. **灾后损失评估**：统计被淹没建筑、道路数量，辅助灾情上报与损失测算
3. **防汛智慧平台**：接入无人机巡检数据流，实现洪涝区域实时可视化
4. **遥感分割算法科研**：U‑Net、SegFormer、YOLO‑Seg等航拍洪涝地物分割模型训练
5. **城市内涝仿真分析**：为城市排水、内涝风险预测提供标注数据集样本

## YOLO‑Seg yaml配置文件 flood_segment.yaml
```yaml
path: ./
train: images/train
val: images/val
test: images/test

names:
  0: water
  1: building
  2: building_flooded
  3: road
  4: road_flooded
  5: background
```

## YOLO‑Seg训练代码
```python
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n‑seg.pt")
    results = model.train(
        data="flood_segment.yaml",
        epochs=50,
        imgsz=512,
        batch=8,
        device=0,
        project="flood_result",
        name="yolov11_seg_train"
    )
```

## 分割推理代码
```python
from ultralytics import YOLO
model = YOLO("runs/segment/yolov11_seg_train/weights/best.pt")
model.predict(source="flood.jpg", save=True, show_labels=True)
```


