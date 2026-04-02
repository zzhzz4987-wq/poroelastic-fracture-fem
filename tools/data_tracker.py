import os
import csv
import matplotlib             # 新增这一行
matplotlib.use('Agg')         # 新增这一行：强制使用无头渲染后端
import matplotlib.pyplot as plt
import numpy as np

# 全局美化：设置论文级的大字体和科学印刷体
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 13,
    'mathtext.fontset': 'stix', # 让公式(如 W, Q)更好看
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.7
})

def export_and_visualize_metrics(metrics_dict, output_dir, enable_plotting=True):
    """
    将时间序列的全局物理量导出为综合 CSV，并自动独立绘制四幅高清出版级曲线图。
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 1. 安全提取数据 (防止第一步还没数据时报错)
    if not metrics_dict.get('Max_Pressure'):
        return
        
    times = [point[0] for point in metrics_dict['Max_Pressure']]
    max_p = [point[1] for point in metrics_dict['Max_Pressure']]
    max_w = [point[1] for point in metrics_dict['Max_Aperture']]
    c_len = [point[1] for point in metrics_dict['Crack_Length']]
    energy = [point[1] for point in metrics_dict['Energy']]
    work = [point[1] for point in metrics_dict['Injected_Work']]

    # 2. 写入综合 CSV 数据文件 (方便后续用 Origin 或 Excel 处理)
    csv_filepath = os.path.join(output_dir, "global_metrics.csv")
    with open(csv_filepath, mode="w", encoding="utf-8", newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Time(s)', 'Max_Pressure(Pa)', 'Max_Aperture(m)', 'Crack_Length(m)', 'Total_Energy(J)', 'Injected_Work(J)'])
        for i in range(len(times)):
            writer.writerow([times[i], max_p[i], max_w[i], c_len[i], energy[i], work[i]])

    # 3. 分别绘制并独立导出四幅高清曲线图
    if enable_plotting and len(times) >= 2: # 至少两个点才能连成线
        
        # 建立一个独立的绘图输出文件夹，让目录更整洁
        plot_dir = os.path.join(output_dir, "history_plots")
        os.makedirs(plot_dir, exist_ok=True)
        
        # ----------------------------------------------------
        # 图 1: 最大压力随时间变化
        # ----------------------------------------------------
        fig1, ax1 = plt.subplots(figsize=(7, 5))
        ax1.plot(times, max_p, color='#2b8cbe', linewidth=2.5, label='Pressure')
        ax1.set_ylabel('Maximum pressure [Pa]')
        ax1.set_xlabel('Time [s]')
        ax1.set_xlim(left=0)
        ax1.legend(loc='lower right')
        fig1.savefig(os.path.join(plot_dir, "history_max_pressure.png"), dpi=300, bbox_inches='tight')
        fig1.savefig(os.path.join(plot_dir, "history_max_pressure.pdf"), dpi=500, bbox_inches='tight')
        plt.close(fig1)

        # ----------------------------------------------------
        # 图 2: 最大裂缝开度随时间变化
        # ----------------------------------------------------
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        ax2.plot(times, max_w, color='#2b8cbe', linewidth=2.5, label='Aperture')
        ax2.set_ylabel("Maximum fracture's aperture [m]")
        ax2.set_xlabel('Time [s]')
        ax2.set_xlim(left=0)
        ax2.legend(loc='lower right')
        fig2.savefig(os.path.join(plot_dir, "history_max_aperture.png"), dpi=300, bbox_inches='tight')
        fig2.savefig(os.path.join(plot_dir, "history_max_aperture.pdf"), dpi=500, bbox_inches='tight')
        plt.close(fig2)

        # ----------------------------------------------------
        # 图 3: 裂缝长度随时间变化
        # ----------------------------------------------------
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        ax3.plot(times, c_len, color='black', linewidth=2.5, label='Simulated Length')
        ax3.set_ylabel('Length of the fracture [m]')
        ax3.set_xlabel('Time [s]')
        ax3.set_xlim(left=0)
        ax3.legend(loc='upper left')
        fig3.savefig(os.path.join(plot_dir, "history_fracture_length.png"), dpi=300, bbox_inches='tight')
        fig3.savefig(os.path.join(plot_dir, "history_fracture_length.pdf"), dpi=500, bbox_inches='tight')
        plt.close(fig3)

        # ----------------------------------------------------
        # 图 4: 能量与注入流体做功对比
        # ----------------------------------------------------
        fig4, ax4 = plt.subplots(figsize=(7, 5))
        ax4.plot(times, energy, color='#2b8cbe', linewidth=2.5, label=r'$W(\mathbf{u}, p, d, p_\Gamma)$')
        ax4.plot(times, work, color='black', linewidth=2.5, label=r'$Q(t)$')
        ax4.set_ylabel('Energy / Work [J]')
        ax4.set_xlabel('Time [s]')
        ax4.set_xlim(left=0)
        ax4.set_ylim(bottom=0)
        ax4.legend(loc='upper left')
        fig4.savefig(os.path.join(plot_dir, "history_energy.png"), dpi=300, bbox_inches='tight')
        fig4.savefig(os.path.join(plot_dir, "history_energy.pdf"), dpi=500, bbox_inches='tight')
        plt.close(fig4)