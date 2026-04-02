import os
import time
import numpy as np
import matplotlib             # 新增这一行
matplotlib.use('Agg')         # 新增这一行：强制使用无头渲染后端
import matplotlib.pyplot as plt
from ufl import *
from dune.fem.view import adaptiveLeafGridView, geometryGridView
from dune.fem.space import dglagrange, combined
from dune.fem.scheme import galerkin
from dune.mmesh import interfaceIndicator, normals, skeleton, trace, monolithicSolve

class PoroelasticSolver:
    """混合维度多孔弹性求解器 (含固体骨架、基质孔隙流体、1D 离散裂缝流体)"""
    def __init__(self, bulk_grid, config, igrid=None, damage_field=1, order=1):
        self.grid = bulk_grid
        self.cfg = config
        self.damage_field = damage_field

        # 提取 DUNE-mmesh 接口网格
        self.igrid = adaptiveLeafGridView(bulk_grid.hierarchicalGrid.interfaceGrid) if igrid is None else igrid

        # ==================================
        # 1. 建立 2D 实体空间 (Combined Space: u + p_bulk)
        # ==================================
        self.space_u = dglagrange(bulk_grid, dimRange=config.dim, order=order)
        self.space_p_bulk = dglagrange(bulk_grid, order=1)
        self.space_combined = combined(self.space_u, self.space_p_bulk)

        u_x, u_y, self.p_bulk_trial = TrialFunction(self.space_combined)
        v_x, v_y, self.p_bulk_test  = TestFunction(self.space_combined)
        self.u_trial = as_vector([u_x, u_y])
        self.v_test  = as_vector([v_x, v_y])

        # 初始化 2D 场变量
        u0, p0 = config.u_initial_val, config.p_matrix_initial
        self.sol_current = self.space_combined.interpolate([u0[0], u0[1], p0], name="combined_sol")
        self.sol_history = self.sol_current.copy()

        # 分离出便于调用的子场视图
        self.u_field = as_vector([self.sol_current[0], self.sol_current[1]])
        self.u_field_old = as_vector([self.sol_history[0], self.sol_history[1]])
        self.p_bulk_field = self.sol_current[2]
        self.p_bulk_old = self.sol_history[2]

        # ==================================
        # 2. 建立 1D 裂缝骨架空间 (Interface Space: p_frac)
        # ==================================
        self.ispace = dglagrange(self.igrid, order=1)
        self.p_frac_trial = TrialFunction(self.ispace)
        self.p_frac_test  = TestFunction(self.ispace)

        self.p_frac_field = self.ispace.interpolate([config.p_frac_initial], name="p_frac")
        self.p_frac_old = self.p_frac_field.copy()
        
        self.fracture_aperture = 0 # 裂缝宽度缓存

    def _assemble_system(self, verbose=False):
        """调度装配过程，将庞杂的 PDE 拆分为三个高内聚方法"""
        self.Indicator_frac = interfaceIndicator(self.igrid)
        self.normal_vec = normals(self.igrid)
        
        # 核心算子装配
        res_u = self._assemble_solid_mechanics()
        res_p_bulk = self._assemble_bulk_fluid()
        res_p_frac = self._assemble_fracture_fluid()

        # 合并 2D 方程 (力学 + 基质流体)
        self.scheme_bulk = galerkin([res_u + res_p_bulk == 0], solver=("suitesparse", "umfpack"),
                                    parameters={"newton.verbose": verbose, "newton.tolerance": 1e-5})
        
        # 独立的 1D 方程 (裂缝流动)
        self.scheme_frac = galerkin([res_p_frac == 0], solver=("suitesparse", "umfpack"))

    def _assemble_solid_mechanics(self):
        """装配位移场弱形式 (含 DG 粘聚力与流体耦合力)"""
        cfg = self.cfg
        n = FacetNormal(self.space_combined)
        h = avg(CellVolume(self.space_combined)) / FacetArea(self.space_combined)
        h_bnd = CellVolume(self.space_combined) / FacetArea(self.space_combined)
        x = SpatialCoordinate(self.space_combined)

        u, v = self.u_trial, self.v_test
        p_m = self.p_bulk_trial
        I_frac = self.Indicator_frac
        p_gamma = avg(skeleton(self.p_frac_field)) # 获取面上的一维压力平均值

        # 有效应力定义
        sigma_total = cfg.degradation_func(self.damage_field) * cfg.stress_active(u) + \
                      cfg.stress_passive(u) - cfg.biot_alpha * p_m * cfg.identity_tensor

        # 体积分：弹性能量变分
        res_u = inner(sigma_total, cfg.sym_strain(v)) * dx

        # DG 面内积分：确保固体位移在完好基质间连续
        penalty_u = (cfg.lame_lambda + 2 * cfg.lame_mu) * cfg.leak_off_coef
        res_u += (penalty_u / h) * inner(jump(u), jump(v)) * (1 - I_frac + cfg.residual_stiffness) * dS
        res_u -= dot(dot(avg(sigma_total), n('+')), jump(v)) * (1 - I_frac + cfg.residual_stiffness) * dS

        # 狄利克雷边界条件
        res_u += (penalty_u / h_bnd) * inner(u - as_vector(cfg.u_dirichlet_val), v) * cfg.is_dirichlet_boundary(x) * ds
        res_u -= dot(dot(sigma_total, n), v) * cfg.is_dirichlet_boundary(x) * ds

        # 流体作用在裂缝面的净水压力做功
        frac_push_force = p_gamma - p_gamma**2 / (2 * cfg.biot_modulus)
        res_u += inner(frac_push_force * n('+'), v('+')) * I_frac * dS
        res_u += inner(frac_push_force * n('-'), v('-')) * I_frac * dS

        return res_u

    def _assemble_bulk_fluid(self):
        """装配 2D 基质孔隙流体方程"""
        cfg = self.cfg
        n = FacetNormal(self.space_combined)
        h = avg(CellVolume(self.space_combined)) / FacetArea(self.space_combined)
        x = SpatialCoordinate(self.space_combined)

        u, p_m, v_p = self.u_trial, self.p_bulk_trial, self.p_bulk_test
        u_old, p_m_old = self.u_field_old, self.p_bulk_old
        I_frac = self.Indicator_frac
        p_gamma = avg(skeleton(self.p_frac_field))
        
        # 储流压缩项 (Biot 演化)
        zeta_current = p_m / cfg.biot_modulus + cfg.biot_alpha * div(u)
        zeta_history = p_m_old / cfg.biot_modulus + cfg.biot_alpha * div(u_old)
        
        res_p = inner((zeta_current - zeta_history) / cfg.tau, v_p) * dx
        
        # 达西渗流传导项
        mobility = cfg.perm_matrix_tensor / cfg.viscosity
        res_p += inner(dot(mobility, grad(p_m)), grad(v_p)) * dx

        # DG 连续性约束 (仅在无裂缝的面上生效 1 - I_frac)
        penalty_p = dot(dot(cfg.perm_matrix_tensor, n('+')), n('+')) / cfg.viscosity * cfg.leak_off_coef
        res_p += (penalty_p / h) * inner(jump(p_m), jump(v_p)) * (1 - I_frac) * dS
        res_p -= dot(dot(avg(dot(mobility, grad(p_m))), n('+')), jump(v_p)) * (1 - I_frac) * dS

        # 2D 向 1D 的 Leak-off 泄漏交互项
        aperture_w = cfg.calc_aperture(u('+'), u('-'), n('+'))
        
        def leak_flux(p_bulk_side, p_frac_center, normal, width):
            # 泄漏通量公式： - 2*(Kn/eta) / max(w, 1e-3) * (p_frac - p_bulk)
            return -2.0 * (cfg.calc_normal_permeability(normal) / cfg.viscosity) / \
                   conditional(width < 1e-3, 1e-3, width) * (p_frac_center - p_bulk_side)

        res_p += leak_flux(p_m('+'), p_gamma, n('+'), aperture_w) * v_p('+') * I_frac * dS
        res_p += leak_flux(p_m('-'), p_gamma, n('-'), aperture_w) * v_p('-') * I_frac * dS

        # 外部源项注入
        res_p -= cfg.fluid_source_term(x) * v_p * dx
        return res_p

    def _assemble_fracture_fluid(self):
        """装配 1D 裂缝骨架内部的流体偏微分方程"""
        cfg = self.cfg
        n_g = FacetNormal(self.ispace)
        h_g = avg(CellVolume(self.ispace)) / FacetArea(self.ispace)
        x_g = SpatialCoordinate(self.ispace)

        p_f, v_f = self.p_frac_trial, self.p_frac_test
        p_f_old = self.p_frac_old
        
        # 使用 trace 获取严格贴合在交界面上的位移
        tr_u_p = as_vector([trace(self.sol_current, restrictTo='+')[0], trace(self.sol_current, restrictTo='+')[1]])
        tr_u_m = as_vector([trace(self.sol_current, restrictTo='-')[0], trace(self.sol_current, restrictTo='-')[1]])
        
        tr_u_old_p = as_vector([trace(self.sol_history, restrictTo='+')[0], trace(self.sol_history, restrictTo='+')[1]])
        tr_u_old_m = as_vector([trace(self.sol_history, restrictTo='-')[0], trace(self.sol_history, restrictTo='-')[1]])

        # 动态裂缝宽度
        w_current = cfg.calc_aperture(tr_u_p, tr_u_m, self.normal_vec)
        w_history = cfg.calc_aperture(tr_u_old_p, tr_u_old_m, self.normal_vec)
        self.fracture_aperture = w_current # 存入缓存供输出

        transmissibility = w_current * cfg.calc_fracture_transmissibility(w_current) / cfg.viscosity
        
        # 裂缝内部压缩项与宽度演化膨胀项
        res_f  = inner(w_current * ((p_f - p_f_old) / cfg.biot_modulus) / cfg.tau, v_f) * dx
        res_f += (w_current - w_history) / cfg.tau * v_f * dx
        
        # 裂缝内达西流
        res_f += inner(transmissibility * grad(p_f), grad(v_f)) * dx

        # DG 面惩罚 (处理骨架网格交界处的连通性)
        penalty_f = avg(transmissibility) * cfg.leak_off_coef
        res_f += (penalty_f / h_g) * inner(jump(p_f), jump(v_f)) * dS
        res_f -= inner(avg(transmissibility * grad(p_f)), n_g('+')) * jump(v_f) * dS

        # 同样需要减去反向的 Leak-off (质量守恒)
        tr_p_m_plus = trace(self.sol_current)[2]('+')
        tr_p_m_minus = trace(self.sol_current)[2]('-')
        
        def leak_flux_reverse(p_bulk_side, p_frac_center, normal, width):
            return -2.0 * (cfg.calc_normal_permeability(normal) / cfg.viscosity) / \
                   conditional(width < 1e-3, 1e-3, width) * (p_frac_center - p_bulk_side)

        res_f -= leak_flux_reverse(tr_p_m_plus, p_f, self.normal_vec, w_current) * v_f * dx
        res_f -= leak_flux_reverse(tr_p_m_minus, p_f, self.normal_vec, w_current) * v_f * dx

        res_f -= w_current * cfg.fluid_source_term(x_g) * v_f * dx
        return res_f

    def solve_system(self, verbose=False):
        """执行全隐式混合维度耦合求解，内建自适应时间步长调整 (Adaptive Time-Stepping)"""
        if not hasattr(self, 'scheme_bulk'):
            self._assemble_system(verbose=verbose)

        start = time.time()
        tau = self.cfg.tau

        def attempt_solve():
            return monolithicSolve(schemes=(self.scheme_bulk, self.scheme_frac),
                                   targets=(self.sol_current, self.p_frac_field),
                                   tol=1e9, f_tol=1e-5, verbose=verbose, iter=10)

        is_converged = attempt_solve()

        # 如果发散，进行时间步切割 (Cut-back)
        retry_count = 0
        while not is_converged and retry_count < 10:
            # 状态回滚
            self.sol_current.assign(self.sol_history)
            self.p_frac_field.assign(self.p_frac_old)
            
            # dt 减半
            tau.assign(tau.value / 2.0)
            print(f"    [警告] 牛顿法未收敛，触发时间步缩减 dt = {tau.value:.4e}")
            is_converged = attempt_solve()
            retry_count += 1

        # 收敛后，如果切割过，逐步恢复到标准时间步
        while tau.value < self.cfg.dt - 1e-14:
            tau.assign(tau.value * 2.0)
            print(f"    [恢复] 增加时间步至 dt = {tau.value:.4e}")
            is_converged = attempt_solve()
            assert is_converged

        if verbose:
            print(f"    - 多孔弹性方程求解耗时: {time.time() - start:.2f} s")

    def push_history_states(self):
        """时间步推进，更新历史状态"""
        self.sol_history.assign(self.sol_current)
        self.p_frac_old.assign(self.p_frac_field)

    def export_vtk(self, step, directory='out', prefix=''):
        """
        同步导出 2D 基质场和 1D 裂缝场的 VTK 数据。
        映射逻辑：
        - Bulk: 位移(u0, u1, 0), 基质压力(p), 损伤场(d)
        - Fracture: 裂缝压力(p_f), 开度(w)
        """
        # 1. 路径准备
        model_name = getattr(self.cfg, 'model_name', 'sim_results')
        base_path = os.path.join(directory, model_name, 'vtk')
        if not os.path.exists(base_path):
            os.makedirs(base_path, exist_ok=True)
        
        # 构造文件前缀
        file_tag = f"{prefix}-" if prefix else ""
        
        # 2. 导出 2D 体网格数据 (Bulk)
        # 将位移场 u 从 sol_current 中提取并补齐 3D 分量
        u_vct = [self.sol_current[0], self.sol_current[1], 0]
        p_bulk = self.sol_current[2]
        
        bulk_plots = {
            "displacement": u_vct,
            "pressure_matrix": p_bulk,
            "damage": self.damage_field # 传入构造函数的相场变量
        }
        
        bulk_file = os.path.join(base_path, f"{file_tag}bulk-{step:04d}")
        self.grid.writeVTK(bulk_file, pointdata=bulk_plots, nonconforming=True)

        # 3. 导出 1D 界面网格数据 (Fracture)
        if self.igrid is not None:
            # 使用类中缓存的 self.fracture_aperture
            frac_plots = {
                "pressure_fracture": self.p_frac_field,
                "aperture": self.fracture_aperture
            }
            
            frac_file = os.path.join(base_path, f"{file_tag}fracture-{step:04d}")
            self.igrid.writeVTK(frac_file, pointdata=frac_plots, nonconforming=True)
            
        if step == 0:
            print(f"💾 数据已初始化导出至: {base_path}")

    def plot_data(self, step, directory='out'):
        """
        参照原作者源代码重构：使用 geometryGridView 根据位移场使网格变形，
        从而在视觉上真实展现裂缝的张开 (严格采用 scale=3)。
        （已禁用自动网格线，叠加绘制裂缝内部压力，并使用 jet 经典红蓝配色）
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FormatStrFormatter, MultipleLocator
        from dune.fem.space import dglagrange
        from dune.fem.plotting import plotPointData
        from dune.fem.view import geometryGridView
        from ufl import SpatialCoordinate, as_vector
        
        try:
            plot_dir = os.path.join(directory, self.cfg.model_name, 'field_plots')
            os.makedirs(plot_dir, exist_ok=True)
            
            # ==========================================
            # 1. 生成变形网格 (Warped Grid)
            # ==========================================
            scale = 3  # 严格按照原作者代码保留放大倍数为 3
            x = SpatialCoordinate(self.sol_current.space)
            u_vec = as_vector([self.sol_current[0], self.sol_current[1]])
            
            # 必须使用系统原生的 self.space_u 进行插值
            uhInterp = self.space_u.interpolate(x + u_vec * scale, name="uhInterp")
            
            # 生成随位移变形的新视界 (Geometry Grid View)
            geoGrid = geometryGridView(uhInterp)

            # ==========================================
            # 2. 在原网格和变形网格上分别建立空间
            # ==========================================
            space_scalar_p = dglagrange(self.grid, order=1)
            space_scalar_u = dglagrange(self.grid, order=2)
            
            # 建立附着在【变形网格】上的标量空间
            spacepgeo = dglagrange(geoGrid, order=1)
            spaceugeo = dglagrange(geoGrid, order=2)

            # 先在原网格上插值提取分量
            ph0 = space_scalar_p.interpolate(self.sol_current[2], name="p")
            uh0x = space_scalar_u.interpolate(self.sol_current[0], name="ux")
            uh0y = space_scalar_u.interpolate(self.sol_current[1], name="uy")
            
            # 将数据强行塞给变形网格上的函数
            #phgeo = spacepgeo.function(name="phgeo")
            uhgeox = spaceugeo.function(name="uhgeox")
            uhgeoy = spaceugeo.function(name="uhgeoy")
            dhgeo = spacepgeo.function(name="dhgeo")

            #phgeo.as_numpy[:] = ph0.as_numpy
            uhgeox.as_numpy[:] = uh0x.as_numpy
            uhgeoy.as_numpy[:] = uh0y.as_numpy
            dhgeo.as_numpy[:] = self.damage_field.as_numpy

            # ==========================================
            # 3. 绘图格式工具
            # ==========================================
            def setLocatorAndFormatter(ax=plt.gca()):
                ax.xaxis.set_major_locator(MultipleLocator(1.0))
                ax.xaxis.set_major_formatter(FormatStrFormatter('%1.0f'))
                ax.yaxis.set_major_locator(MultipleLocator(1.0))
                ax.yaxis.set_major_formatter(FormatStrFormatter('%1.0f'))
                plt.tight_layout()

            def getClim(data_list):
                return [np.min([np.min(d.as_numpy) for d in data_list]), 
                        np.max([np.max(d.as_numpy) for d in data_list])]

            def colorBar(clim, scientific=True):
                eps = 1e-2 * (clim[1] - clim[0]) if clim[1] > clim[0] else 1e-2
                ticks_arr = [clim[0]] if clim[1] == clim[0] else np.linspace(clim[0] + eps, clim[1] - eps, 5, endpoint=True)
                return {
                    'ticks': ticks_arr,
                    'format': '%1.2e' if scientific else '%.2f',
                    'extendfrac': 0
                }

            # ==========================================
            # 4. 执行绘图并导出 (💡 已全部加入 cmap="jet")
            # ==========================================
            
            # --- 基质压力 Pressure + 裂缝流体压力 ---
            fig, ax = plt.subplots(figsize=(5, 4))
            clim_p = getClim([ph0, self.p_frac_field]) 
            # 绘制底层基质压力
            plotPointData(ph0, figure=(fig, ax), gridLines=None, clim=clim_p, colorbar=colorBar(clim_p), cmap="jet")
            # 叠加绘制 1D 裂缝内部高压
            plotPointData(self.p_frac_field, figure=(fig, ax), linewidth=0.01, colorbar=None, clim=clim_p, cmap="jet")
            
            setLocatorAndFormatter(ax)
            ax.grid(False)
            plt.savefig(os.path.join(plot_dir, f'plot-pressure-{step}.png'), dpi=300, bbox_inches="tight")
            
            # --- X方向位移 Displacement X ---
            fig, ax = plt.subplots(figsize=(5, 4))
            clim_ux = getClim([uhgeox]) 
            plotPointData(uhgeox, figure=(fig, ax), gridLines=None, clim=clim_ux, colorbar=colorBar(clim_ux), cmap="jet")
            setLocatorAndFormatter(ax)
            ax.grid(False)
            plt.savefig(os.path.join(plot_dir, f'plot-displacementx-{step}.png'), dpi=300, bbox_inches="tight")
            
            # --- Y方向位移 Displacement Y ---
            fig, ax = plt.subplots(figsize=(5, 4))
            clim_uy = getClim([uhgeoy]) 
            plotPointData(uhgeoy, figure=(fig, ax), gridLines=None, clim=clim_uy, colorbar=colorBar(clim_uy), cmap="jet")
            setLocatorAndFormatter(ax)
            ax.grid(False)
            plt.savefig(os.path.join(plot_dir, f'plot-displacementy-{step}.png'), dpi=300, bbox_inches="tight")
            
            # --- 相场损伤 Phase Field ---
            fig, ax = plt.subplots(figsize=(5, 4))
            plotPointData(dhgeo, figure=(fig, ax), gridLines=None, clim=[0,1], colorbar=colorBar([0,1], False), cmap="viridis")
            setLocatorAndFormatter(ax)
            ax.grid(False)
            plt.savefig(os.path.join(plot_dir, f'plot-phasefield-{step}.png'), dpi=300, bbox_inches="tight")
            
            plt.close('all')
            print(f"    🖼️ [步数 {step}] 变形云图导出成功！")

        except Exception as e:
            import traceback
            print(f"    ⚠️ 逐帧云图绘制失败: {e}")
            traceback.print_exc()