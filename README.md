# 上海中心城区城市可步行性评价工作流

这是一个独立的城市可步行性研究项目，与上层目录中的房价分析示例完全隔离。项目默认使用 OpenStreetMap 真实开放数据，评价上海中心城区 500m 网格尺度的综合可步行性。

## 研究范围

默认研究区包含 7 个上海中心城区行政区：

- Huangpu District
- Xuhui District
- Changning District
- Jing'an District
- Putuo District
- Hongkou District
- Yangpu District

v1 默认不包含浦东新区。若后续需要研究陆家嘴或浦东内环，建议扩展为自定义边界输入。

## 数据来源

本项目仅使用真实开放数据，不生成合成地理数据：

- 行政边界：OpenStreetMap Nominatim / OSMnx geocoder
- 步行路网：OpenStreetMap / OSMnx，`network_type="walk"`
- POI：OpenStreetMap features，包括餐饮零售、教育、医疗、公园绿地、公共交通、文化休闲六类

如果外部数据下载失败，程序会直接停止并提示错误。

仓库默认不跟踪大体量原始下载文件与处理中间缓存：

- `data/raw/shanghai-260422.osm.pbf` 需本地手动下载后放入目录
- `data/processed/` 为运行过程中生成的缓存文件，不提交到 GitHub
- `outputs/` 中保留的是一次完整运行后的示例结果，便于直接查看论文图表风格

## 方法概述

1. 获取并合并研究区行政边界。
2. 下载研究区步行路网与六类 POI。
3. 生成 500m 网格并裁剪到研究区范围。
4. 计算路网形态指标：交叉口密度、步行道路密度、平均节点度。
5. 基于步行网络计算 400m、800m、1200m 内 POI 可达性。
6. 计算到各类最近 POI 的网络距离。
7. 构建综合可步行性指数：

```text
类别可达性得分 = 0.5 * POI数量标准化得分 + 0.5 * 最近距离反向标准化得分
路网形态得分 = 交叉口密度、道路密度、平均节点度标准化后的均值
综合可步行性指数 = 0.70 * 六类POI可达性均值 + 0.30 * 路网形态得分
```

## 环境准备

建议 Python 3.10 及以上。

```bash
cd walkability_project
python3 -m pip install -r requirements.txt --user --break-system-packages
```

## 运行

烟测模式只处理少量网格，用于验证数据下载与计算流程：

```bash
bash run_walkability.sh --smoke
```

完整运行：

```bash
bash run_walkability.sh
```

## 输出文件

```text
outputs/
├── figures/
│   ├── network_structure.png
│   ├── poi_distribution.png
│   └── walkability_index.png
├── geodata/
│   ├── poi_points.gpkg
│   ├── study_area.gpkg
│   └── walkability_grid.gpkg
├── maps/
│   └── walkability_index.html
├── tables/
│   ├── descriptive_statistics.csv
│   ├── district_summary.csv
│   ├── grid_walkability_metrics.csv
│   ├── poi_category_summary.csv
│   └── spatial_autocorrelation.csv
└── walkability_report.md
```

## 论文写作结构建议

1. 研究区与数据来源
2. 指标体系构建
3. 步行网络可达性计算方法
4. 综合可步行性指数构建
5. 空间分异与热点区域解释
6. 规划启示与局限性

## 注意事项

- OSM 数据质量会影响研究结果，正式论文建议对关键区域抽样核验。
- Nominatim 和 Overpass 服务可能限流，完整运行可能耗时较长。
- 该工作流不包含房价、机器学习或 SHAP 分析；如需研究可步行性对房价的影响，建议另建融合工作流。
