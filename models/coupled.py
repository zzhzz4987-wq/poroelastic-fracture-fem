import time
from dune.fem.function import integrate
from models.phasefield import PhaseFieldSolver

class StaggeredCouplingManager:
    """
    流固耦合与相场断裂的交替求解器 (Alternating Minimization Orchestrator)
    替代了原版的 Coupled 类。
    """
    def __init__(self, PoroelasticClass, bulk_grid, config_obj, interface_grid=None):
        self.grid = bulk_grid
        self.config = config_obj
        
        # 实例化两大求解核心
        self.poro_solver = PoroelasticClass(bulk_grid, config_obj, igrid=interface_grid, order=2)
        self.pf_solver = PhaseFieldSolver(bulk_grid, config_obj)

        # 内存指针绑定：让孔隙弹性模型能读取相场，相场模型能读取位移
        self.poro_solver.damage_field = self.pf_solver.d_field
        self.pf_solver.displacement_field = self.poro_solver.u_field

        # 用于收敛性检查的历史缓存
        self.d_field_prev_iter = self.pf_solver.d_field.copy()

    def solve_timestep(self, verbose=False, output_step=None):
        """执行单个时间步内的交替牛顿迭代"""
        if output_step is not None:
            self.poro_solver.export_vtk(step=output_step, prefix="pre_iter")

        start_time = time.time()
        iteration = 0
        l2_error = 1.0  # 初始误差
        tolerance = 1e-3
        
        # 只要误差大于容差，或者至少保证跑 2 次迭代（确保物理量充分传递）
        while l2_error > tolerance or iteration < 2:
            # 记录本轮迭代前的相场状态
            self.d_field_prev_iter.assign(self.pf_solver.d_field)
            
            # 1. 在固定裂缝拓扑下，求解多孔弹性力学 (位移与压力)
            self.poro_solver.solve_system(verbose=verbose)
            
            # 2. 在固定位移场下，求解裂缝演化 (相场)
            self.pf_solver.solve_system(verbose=verbose)

            # 计算相场变量在两次迭代间的 L2 范数差值
            error_squared_integral = integrate(self.grid, (self.pf_solver.d_field - self.d_field_prev_iter)**2, order=2)
            l2_error = error_squared_integral ** 0.5

            if verbose:
                print(f"  [耦合迭代 {iteration}] 相场残差 (L2 Norm) = {l2_error:.4g}")

            iteration += 1

        if verbose:
            print(f"==> 本时间步耦合求解收敛，耗时: {time.time() - start_time:.2f} 秒，共迭代 {iteration} 次")

        return iteration