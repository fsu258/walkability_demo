# 上海中心城区城市可步行性评价报告

## 数据与范围
- 数据来源: OpenStreetMap 真实开放数据
- 研究区: 黄浦、徐汇、长宁、静安、普陀、虹口、杨浦
- 分析单元: 500m 网格
- 运行模式: 完整模式
- 网格数量: 1260
- POI 数量: 18071

## 指标体系
- POI 可达性: 六类生活圈设施的网络距离可达性和最近距离。
- 路网形态: 交叉口密度、步行道路密度和平均节点度。
- 综合指数: 0.70 * POI 可达性 + 0.30 * 路网形态。

## 主要结果
- 综合可步行性均值: 0.4177
- 综合可步行性中位数: 0.4089
- 最高均值行政区: Hongkou District
- Moran's I: 0.35247561759817886
- Moran's I p-value: 0.001

## 可步行性等级分布
- Very Low: 252
- Low: 252
- Medium: 252
- High: 252
- Very High: 252

## POI 分类统计
- Food and retail: 5937
- Education: 1138
- Healthcare: 322
- Parks and green space: 1727
- Public transit: 8357
- Culture and leisure: 590

## 输出文件
- 表格: outputs/tables/
- 空间数据: outputs/geodata/
- 静态图: outputs/figures/
- 交互地图: outputs/maps/walkability_index.html

## 局限性
- OSM 数据由社区维护，部分 POI 或步行路径可能存在缺失。
- v1 未引入人口、就业、街景安全性或环境舒适度指标。
- 默认研究区不包含浦东新区，跨江联系和陆家嘴地区需后续自定义边界分析。