import argparse
import os
import time
import numpy as np

# 导入 DUNE 核心库
from dune.grid import reader
from dune.mmesh import mmesh, interfaceIndicator, normals
from dune.fem.view import adaptiveLeafGridView
from dune.fem import adapt
from dune.fem.function import integrate

# 导入我们专属重构的模块
from physics_config.constitutive import PoroelasticConstitutive
from models.poroelastic import PoroelasticSolver
from models.coupled import StaggeredCouplingManager
from tools.dynamic_fracture import update_fracture_topology
from tools.data_tracker import export_and_visualize_metrics

from ufl import dot, grad

def run_simulation(scenario, hf, total_time=10.0, enable_plot=True, verbose=True):
    """
    核心执行函数：完全由外部显式传参，不再内部解析命令行
    """
    print(f"\n{'='*50}")
    print(f"🚀 启动模拟 | 算例: {scenario} | 局部网格尺寸: {hf}")
    print(f"{'='*50}")
    
    start_time = time.time()

    # 1. 物理配置初始化 (显式传参)
    config = PoroelasticConstitutive(scenario_id=scenario, h_frac=hf, total_time=total_time)

    # 2. 网格与 DUNE 环境加载
    mesh = mmesh((reader.gmsh, config.msh_filepath), config.dim)
    config.mesh_module.inject_dune_interface(mesh, width=config.domain_length, height=config.domain_length)
    
    bulk_grid = adaptiveLeafGridView(mesh)
    interface_grid = adaptiveLeafGridView(bulk_grid.hierarchicalGrid.interfaceGrid)

    # 3. 实例化耦合管理器
    coupled_manager = StaggeredCouplingManager(PoroelasticSolver, bulk_grid, config, interface_grid)
    poro_solver = coupled_manager.poro_solver
    pf_solver = coupled_manager.pf_solver

    # 4. 初始化输出追踪
    metrics = {
        'Energy': [], 
        'Injected_Work': [], 
        'Max_Pressure': [], 
        'Crack_Length': [], 
        'Max_Aperture': [], 
        'Newton_Iters': []
    }
    
    # === 初始化导出 (Step = 0) ===
    step = 0
    t = 0.0
    poro_solver.export_vtk(step=step)
    poro_solver.plot_data(step=step)  # 💡 输出第 0 步的初始场云图

    # 5. 时间步演化主循环
    while t + config.dt < config.time_max + 1e-14:
        step += 1
        t += config.dt
        print(f"\n>>> 时间步 {step} : t = {t:.4g} s")

        total_iters = 0
        topology_changed = True

        while topology_changed:
            # 物理场迭代求解
            total_iters += coupled_manager.solve_timestep(verbose=verbose)

            # 拓扑检测与注入 (JIT C++)
            topology_changed = update_fracture_topology(
                damage_field=pf_solver.d_field,
                interface_pressures=[poro_solver.p_frac_field, poro_solver.p_frac_old],
                crack_threshold=config.threshold_val,
                verbose_output=True
            )
            
            if topology_changed:
                print("    [网格突变] 发现新生裂缝，分别将物理场映射到 2D 和 1D 新网格...")
                
                from dune.fem import adapt
                
                # 💡 1. 专门搬运 2D 体网格 (Bulk) 上的数据
                adapt([
                    pf_solver.d_field,         # 相场损伤
                    poro_solver.sol_current,   # 当前步 (位移+基质压力)
                    poro_solver.sol_history    # 历史步
                ])
                
                # 💡 2. 专门搬运 1D 界面网格 (Fracture Interface) 上的数据
                adapt([
                    poro_solver.p_frac_field,  # 当前步 (裂缝压力)
                    poro_solver.p_frac_old     # 历史步
                ])
                
                # 重新装配刚度矩阵 (因为网格拓扑变了，方程的非零元结构变了)
                poro_solver._assemble_system(verbose=False)
                #pf_solver._assemble_system(verbose=False)
                
                # 重置相场为完好状态 (1.0)，为切开后的新网格进行下一轮牛顿迭代准备
                pf_solver.d_field.interpolate(1)

        # === 5. 数据导出与可视化 (Step > 0) ===
        poro_solver.export_vtk(step=step)
        poro_solver.plot_data(step=step)  # 💡 新增：在循环内输出每一步的 2D 云图
        
        # 物理量提取
        energy_val = config.compute_total_energy(poro_solver, pf_solver.d_field)
        work_val = config.compute_injected_work(poro_solver, update_history=True)
        max_p = np.max(poro_solver.p_frac_field.as_numpy)

        # 💡 使用几何积分法计算精准的动态裂缝长度
        crack_len = integrate(interface_grid, 1, order=0)
               
        w_interp = poro_solver.ispace.interpolate(poro_solver.fracture_aperture, name="w_out")
        max_w = np.max(w_interp.as_numpy)

        metrics['Newton_Iters'].append([t, total_iters])
        metrics['Energy'].append([t, energy_val])
        metrics['Injected_Work'].append([t, work_val])
        metrics['Max_Pressure'].append([t, max_p])
        metrics['Crack_Length'].append([t, crack_len])
        metrics['Max_Aperture'].append([t, max_w])

        # 保存并可视化全局曲线
        output_dir = os.path.join('out', config.model_name)
        export_and_visualize_metrics(metrics, output_dir, enable_plotting=enable_plot)

        # 时间推进，更新历史状态
        poro_solver.push_history_states()

    print(f"\n✅ 任务圆满完成! 总运行时长: {time.time() - start_time:.2f} s")


if __name__ == '__main__':
    # 统一的解析器
    parser = argparse.ArgumentParser(description="Poro-Phase-Field CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # simulate 命令
    sim_parser = subparsers.add_parser('simulate')
    sim_parser.add_argument('--scenario', type=int, default=1)
    sim_parser.add_argument('--hf', type=float, default=0.04)
    sim_parser.add_argument('--time', type=float, default=10.0) 
    sim_parser.add_argument('--batch', action='store_true')

    # plot 命令
    subparsers.add_parser('plot')

    args = parser.parse_args()
    
    if args.command == 'simulate':
        if args.batch:
            for hf_val in [0.04, 0.02, 0.01]:
                run_simulation(scenario=1, hf=hf_val, total_time=args.time)
        else:
            # 💡 把 args.time 传进去
            run_simulation(scenario=args.scenario, hf=args.hf, total_time=args.time)
    elif args.command == 'plot':
        print("绘图功能执行中...")