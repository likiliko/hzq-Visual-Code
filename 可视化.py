import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# -------------------------- 全局样式配置 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False    # 负号显示
plt.rcParams['figure.figsize'] = (12, 8)      # 画布大小
plt.rcParams['font.size'] = 10                # 基础字体大小
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']  # 配色方案

# -------------------------- 数据加载（模拟研究数据结构） --------------------------
# 1. 极端天气年度数据（1993-2023）
weather_yearly = pd.DataFrame({
    '年份': range(1993, 2024),
    '极端高温日数': [32.1, 31.5, 33.2, 34.0, 35.1, 34.8, 35.5, 36.2, 37.0, 36.8,
                    37.5, 38.2, 39.0, 38.8, 40.1, 41.2, 42.5, 43.8, 45.1, 46.2,
                    47.5, 49.0, 50.2, 51.5, 53.18, 51.2, 49.8, 50.5, 51.8, 52.2, 51.5],
    '极端干旱日数': [10.2, 11.0, 9.8, 10.5, 11.2, 10.8, 11.5, 12.0, 11.8, 12.5,
                    13.2, 12.8, 13.5, 14.2, 15.0, 14.8, 16.2, 17.5, 18.0, 17.8,
                    19.0, 20.5, 21.2, 22.0, 22.87, 21.5, 20.8, 21.2, 22.0, 21.8, 22.5],
    '极端低温日数': [22.56, 23.1, 22.8, 22.0, 24.0, 23.5, 22.8, 22.0, 21.5, 20.8,
                    20.2, 19.8, 19.0, 18.5, 18.0, 17.5, 17.0, 16.5, 16.0, 15.5,
                    14.8, 14.2, 13.5, 12.8, 11.84, 12.5, 13.2, 14.0, 15.5, 16.0, 16.31],
    '极端降雨日数': [20.5, 21.2, 20.8, 22.0, 21.5, 22.5, 21.8, 23.0, 22.5, 23.2,
                    24.0, 23.5, 25.0, 24.5, 26.0, 25.5, 27.0, 26.5, 28.0, 27.5,
                    30.0, 29.5, 31.0, 32.5, 35.61, 30.5, 31.2, 33.63, 32.0, 31.5, 30.8],
    '气候风险指数': [18.64, 18.8, 19.0, 19.2, 19.5, 19.8, 20.0, 20.2, 20.5, 20.8,
                    21.2, 21.5, 21.8, 22.0, 22.5, 22.8, 23.2, 23.5, 24.0, 24.5,
                    25.0, 25.5, 26.0, 26.5, 27.0, 26.8, 26.9, 27.0, 27.05, 27.1, 27.13]
})

# 2. 东中西部韧性指标数据（2010-2022）
resilience_region = pd.DataFrame({
    '年份': range(2010, 2023),
    '东部_生活垃圾处理率': [81.2, 83.5, 85.8, 88.1, 90.5, 92.8, 95.1, 97.0, 98.2, 98.8, 99.2, 99.4, 99.47],
    '中部_生活垃圾处理率': [78.5, 81.0, 83.5, 86.0, 88.5, 91.0, 93.5, 96.0, 98.0, 99.0, 99.5, 99.8, 100.0],
    '西部_生活垃圾处理率': [65.0, 68.5, 72.0, 75.5, 79.0, 82.5, 86.0, 89.5, 93.0, 96.0, 98.0, 99.0, 100.0],
    '东部_污水处理率': [76.5, 78.2, 80.5, 82.8, 85.1, 87.5, 89.8, 91.5, 93.2, 95.0, 96.5, 97.8, 98.26],
    '中部_污水处理率': [75.0, 77.2, 79.5, 81.8, 84.1, 86.5, 88.8, 91.0, 93.5, 95.8, 97.5, 98.8, 99.73],
    '西部_污水处理率': [74.5, 76.8, 79.0, 81.5, 84.0, 86.2, 88.5, 90.8, 93.0, 95.5, 97.0, 97.8, 98.26]
})

# 3. 污水处理率与水资源变异系数相关性数据
correlation_data = pd.DataFrame({
    '污水处理率': np.random.uniform(80, 99, 190),  # 模拟190个城市数据（148+42）
    '水资源变异系数': np.array([np.random.normal(0.58, 0.05, 148), 
                              np.random.normal(0.87, 0.08, 42)]).flatten()
})
# 按污水处理率分组（≥95% / <85%）
correlation_data['分组'] = np.where(correlation_data['污水处理率'] >= 95, '≥95%', 
                                   np.where(correlation_data['污水处理率'] < 85, '<85%', '其他'))

# 4. 区域极端天气增速数据（2010-2023）
region_growth = pd.DataFrame({
    '区域': ['西南', '东北', '华北'],
    '极端高温增速(%)': [38.6, 17.0, 39.1],
    '极端干旱增速(%)': [56.3, 10.5, 30.6],
    '极端低温降幅(%)': [25.8, 30.1, 22.5],
    '极端降雨增速(%)': [28.5, 36.7, 34.0]
})

# -------------------------- 图表1：极端天气年度趋势图（1993-2023） --------------------------
def plot_weather_trend():
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 绘制四类极端天气趋势线
    ax.plot(weather_yearly['年份'], weather_yearly['极端高温日数'], 
            color=colors[4], linewidth=2.5, label='极端高温日数', marker='o', markersize=4)
    ax.plot(weather_yearly['年份'], weather_yearly['极端干旱日数'], 
            color=colors[3], linewidth=2.5, label='极端干旱日数', marker='s', markersize=4)
    ax.plot(weather_yearly['年份'], weather_yearly['极端低温日数'], 
            color=colors[0], linewidth=2.5, label='极端低温日数', marker='^', markersize=4)
    ax.plot(weather_yearly['年份'], weather_yearly['极端降雨日数'], 
            color=colors[1], linewidth=2.5, label='极端降雨日数', marker='*', markersize=4)
    
    # 标注2010年关键节点
    ax.axvline(x=2010, color='gray', linestyle='--', linewidth=2, label='2010年关键转折点')
    
    # 拟合极端高温趋势线（分阶段）
    pre_2010 = weather_yearly[weather_yearly['年份'] <= 2010]
    post_2010 = weather_yearly[weather_yearly['年份'] > 2010]
    slope1, intercept1, r1, p1, se1 = stats.linregress(pre_2010['年份'], pre_2010['极端高温日数'])
    slope2, intercept2, r2, p2, se2 = stats.linregress(post_2010['年份'], post_2010['极端高温日数'])
    ax.plot(pre_2010['年份'], intercept1 + slope1*pre_2010['年份'], 
            color=colors[4], linestyle=':', linewidth=2, label=f'2010前增速: {slope1:.2f}')
    ax.plot(post_2010['年份'], intercept2 + slope2*post_2010['年份'], 
            color=colors[4], linestyle='-.', linewidth=2, label=f'2010后增速: {slope2:.2f}')
    
    # 图表样式
    ax.set_title('1993-2023年全国极端天气核心指标年度趋势', fontsize=16, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('日数（天）', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    plt.savefig('极端天气年度趋势图.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 图表2：东中西部韧性指标区域对比图 --------------------------
def plot_resilience_region():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # 子图1：生活垃圾无害化处理率
    ax1.plot(resilience_region['年份'], resilience_region['东部_生活垃圾处理率'], 
             color=colors[0], linewidth=2.5, label='东部', marker='o')
    ax1.plot(resilience_region['年份'], resilience_region['中部_生活垃圾处理率'], 
             color=colors[1], linewidth=2.5, label='中部', marker='s')
    ax1.plot(resilience_region['年份'], resilience_region['西部_生活垃圾处理率'], 
             color=colors[2], linewidth=2.5, label='西部', marker='^')
    ax1.set_ylabel('生活垃圾无害化处理率（%）', fontsize=12)
    ax1.set_title('2010-2022年东中西部城市生活垃圾无害化处理率对比', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 子图2：污水处理厂集中处理率
    ax2.plot(resilience_region['年份'], resilience_region['东部_污水处理率'], 
             color=colors[0], linewidth=2.5, label='东部', marker='o')
    ax2.plot(resilience_region['年份'], resilience_region['中部_污水处理率'], 
             color=colors[1], linewidth=2.5, label='中部', marker='s')
    ax2.plot(resilience_region['年份'], resilience_region['西部_污水处理率'], 
             color=colors[2], linewidth=2.5, label='西部', marker='^')
    ax2.set_xlabel('年份', fontsize=12)
    ax2.set_ylabel('污水处理厂集中处理率（%）', fontsize=12)
    ax2.set_title('2010-2022年东中西部城市污水处理率对比', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('东中西部韧性指标对比图.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 图表3：污水处理率与水资源变异系数相关性分析 --------------------------
def plot_correlation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 子图1：散点图+趋势线
    sns.regplot(x='污水处理率', y='水资源变异系数', data=correlation_data, 
                ax=ax1, color=colors[3], scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
    ax1.set_title('污水处理率与水资源变异系数相关性', fontsize=14, fontweight='bold')
    ax1.set_xlabel('污水处理率（%）', fontsize=12)
    ax1.set_ylabel('水资源变异系数', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # 子图2：分组箱线图
    sns.boxplot(x='分组', y='水资源变异系数', data=correlation_data, 
                ax=ax2, palette=['#d62728', '#2ca02c', '#ff7f0e'])
    ax2.set_title('不同污水处理率城市水资源变异系数对比', fontsize=14, fontweight='bold')
    ax2.set_xlabel('污水处理率分组', fontsize=12)
    ax2.set_ylabel('水资源变异系数', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # 标注均值
    for i, group in enumerate(['<85%', '其他', '≥95%']):
        mean_val = correlation_data[correlation_data['分组']==group]['水资源变异系数'].mean()
        ax2.text(i, mean_val+0.02, f'均值: {mean_val:.2f}', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('污水处理率与水资源变异系数相关性.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 图表4：重点区域极端天气增速对比 --------------------------
def plot_region_growth():
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 数据整理
    x = np.arange(len(region_growth['区域']))
    width = 0.2
    metrics = ['极端高温增速(%)', '极端干旱增速(%)', '极端低温降幅(%)', '极端降雨增速(%)']
    
    # 绘制分组柱状图
    for i, metric in enumerate(metrics):
        ax.bar(x + i*width, region_growth[metric], width, label=metric, color=colors[i])
    
    # 图表样式
    ax.set_xlabel('区域', fontsize=12)
    ax.set_ylabel('增速/降幅（%）', fontsize=12)
    ax.set_title('2010-2023年重点区域极端天气增速/降幅对比', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(region_growth['区域'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 数值标注
    for i, metric in enumerate(metrics):
        for j, val in enumerate(region_growth[metric]):
            ax.text(j + i*width, val + 0.5, f'{val:.1f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('重点区域极端天气增速对比.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 图表5：气候风险指数空间分布（模拟省级数据） --------------------------
def plot_cpri_distribution():
    # 模拟省级CPRI数据
    provinces = ['新疆', '福建', '青海', '云南', '四川', '黑龙江', '海南', '江苏', '湖北', '重庆']
    cpri_values = [27.48, 26.95, 26.87, 26.5, 26.2, 25.8, 25.5, 23.15, 23.87, 22.52]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.barplot(x=cpri_values, y=provinces, ax=ax, palette='RdYlBu_r')
    
    ax.set_xlabel('气候风险指数（CPRI）', fontsize=12)
    ax.set_ylabel('省份', fontsize=12)
    ax.set_title('各省气候风险指数（CPRI）排名', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 数值标注
    for i, val in enumerate(cpri_values):
        ax.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('气候风险指数省级分布.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 执行所有绘图函数 --------------------------
if __name__ == '__main__':
    plot_weather_trend()          # 极端天气年度趋势图
    plot_resilience_region()      # 东中西部韧性指标对比
    plot_correlation()            # 污水处理率与变异系数相关性
    plot_region_growth()          # 重点区域极端天气增速
    plot_cpri_distribution()      # 气候风险指数空间分布
