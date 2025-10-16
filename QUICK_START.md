# TSLA预测工具 - 快速使用指南

## 快速预测工具（推荐）

### 使用方法
```bash
cd d:\Project\tsla_predictor\scripts
python quick_predict.py
```

### 输出内容
1. **当前价格** - 实时TSLA股价
2. **支撑位和阻力位**
   - R2, R1: 阻力位（突破点）
   - S2, S1: 支撑位（买入点）
   - Pivot: 枢轴点
3. **明天预测价格** - 预期涨跌
4. **交易信号**
   - 趋势分析（BULLISH/BEARISH）
   - 操作建议（BUY/SELL/HOLD）
5. **关键交易点位**
   - 入场区间
   - 止损位
   - 目标价位

### 运行速度
⚡ **5-10秒** 完成

---

## 高级预测工具（更准确但慢）

### 使用方法
```bash
cd d:\Project\tsla_predictor\scripts
python tsla_price_predictor.py
```

### 特点
- 使用机器学习模型（GradientBoosting + RandomForest）
- 更准确的价格预测
- 包含置信区间
- 生成可视化图表

### 运行速度
🐌 **1-2分钟**

---

## 改进的分类模型（预测涨跌）

### 使用方法
```bash
cd d:\Project\tsla_predictor\scripts
python tsla_indicator_model.py
```

### 特点
- 预测明天涨跌（不是具体价格）
- 22个技术指标
- 完整回测系统
- 风险指标分析

### 运行速度
🐌 **3-5分钟**（集成模型）

---

## 推荐使用流程

### 日常快速查看
```bash
python quick_predict.py
```
每天开盘前运行，了解：
- 今日价格情况
- 明天预期走势
- 关键交易点位

### 详细分析
```bash
python tsla_price_predictor.py
```
每周运行一次，获取：
- 更精确的预测
- 图表分析
- 模型性能评估

---

## 配置说明

### 修改股票代码
编辑文件开头的 `ticker` 变量：
```python
ticker = "AAPL"  # 改为其他股票
```

### 修改时间周期
```python
period = "3mo"   # 3个月数据（quick_predict.py）
period = "1y"    # 1年数据（tsla_price_predictor.py）
period = "5y"    # 5年数据（tsla_indicator_model.py）
```

---

## 关键指标说明

### 支撑位（Support）
- **S1**: 第一支撑位，价格下跌到这里可能反弹（买入机会）
- **S2**: 第二支撑位，更强的支撑

### 阻力位（Resistance）
- **R1**: 第一阻力位，价格上涨到这里可能回落（卖出机会）
- **R2**: 第二阻力位，突破后有更大涨幅

### 枢轴点（Pivot）
- 价格在Pivot之上 → 偏多
- 价格在Pivot之下 → 偏空

### 移动平均线（MA）
- **MA5, MA10, MA20**: 短期趋势
- **MA50**: 中期趋势
- 价格在MA之上 → 多头趋势
- 价格在MA之下 → 空头趋势

### 风险回报比（Risk/Reward Ratio）
- **> 2:1** → 优秀交易机会
- **> 1:1** → 可接受
- **< 1:1** → 风险太大，等待更好机会

---

## 免责声明

⚠️ **本工具仅供学习和研究使用，不构成投资建议。**
股票投资有风险，请谨慎决策。

---

## 问题排查

### 运行错误
1. 检查网络连接（需要下载股票数据）
2. 确保已安装依赖：`pip install -r requirements.txt`
3. 如果yfinance报错，尝试更新：`pip install --upgrade yfinance`

### 数据获取失败
- yfinance可能暂时无法访问，等待几分钟后重试
- 检查股票代码是否正确

---

## 联系与反馈

如有问题或建议，请查看项目目录下的其他文档。
