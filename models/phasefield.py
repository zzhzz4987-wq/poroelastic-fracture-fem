import os
import time
from ufl import *
from dune.fem.space import dglagrange
from dune.fem.scheme import galerkin
from dune.fem.plotting import plotPointData
import matplotlib.pyplot as plt

class PhaseFieldSolver:
    """相场演化求解器 (基于间断伽辽金法 DG)"""
    def __init__(self, grid, config):
        self.grid = grid
        self.cfg = config
        
        # 定义 1 阶 DG 空间
        self.dg_space = dglagrange(grid, order=1)
        self.d_trial = TrialFunction(self.dg_space)
        self.d_test = TestFunction(self.dg_space)
        
        # 物理场初始化 (初始状态 d=1，代表材料完好)
        self.d_field = self.dg_space.interpolate(1.0, name="damage_field")
        
        # 外部依赖注入的位移场 (等待 Coupled 管理器绑定)
        self.displacement_field = 0

    def _assemble_weak_form(self, verbose=False):
        """核心组装：相场控制方程的变分形式"""
        cfg = self.cfg
        normal = FacetNormal(self.dg_space)
        # 局部网格尺寸 h
        h_element = avg(CellVolume(self.dg_space)) / FacetArea(self.dg_space)
        
        d = self.d_trial
        v_d = self.d_test
        
        # 1. 耗散能的导数项 (包含裂缝表面能与正则化梯度)
        residual_d  = - (cfg.fracture_toughness / cfg.length_scale) * (1 - d) * v_d * dx
        residual_d += inner(cfg.fracture_toughness * cfg.length_scale * grad(d), grad(v_d)) * dx

        # 2. 弹性能驱动力项 (只有当位移场存在时才计算)
        if self.displacement_field != 0:
            active_energy = cfg.energy_active(self.displacement_field)
            residual_d += cfg.degradation_deriv(d) * active_energy * v_d * dx

        # 3. DG 方法的内界面惩罚项 (Symmetric Interior Penalty Galerkin - SIPG)
        penalty_coef = cfg.fracture_toughness * cfg.length_scale * cfg.leak_off_coef
        
        residual_d += (penalty_coef / h_element) * inner(jump(d), jump(v_d)) * dS
        residual_d -= dot(dot(avg(cfg.fracture_toughness * cfg.length_scale * grad(d)), normal('+')), jump(v_d)) * dS

        # 注册并编译装配算子
        self.fem_scheme = galerkin([residual_d == 0], solver=("suitesparse", "umfpack"),
                                   parameters={"newton.verbose": verbose})

    def solve_system(self, verbose=False):
        if not hasattr(self, 'fem_scheme'):
            self._assemble_weak_form(verbose=verbose)

        start = time.time()
        self.fem_scheme.solve(self.d_field)
        
        if verbose:
            print(f"    - 相场方程求解耗时: {time.time() - start:.2f} s")

    # ... 绘图和路径工具函数基本保持不变，为节省篇幅只展示重构的核心 ...