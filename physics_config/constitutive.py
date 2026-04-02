import argparse
from ufl import *
from dune.ufl import Constant
from dune.fem.function import integrate

class PoroelasticConstitutive:
    # 💡 这里的参数现在由 main.py 解析好后直接传进来，不再自行解析命令行
    def __init__(self, scenario_id, h_frac, h_bulk=0.2, dt_initial=0.1, total_time=10):
        self.scenario = scenario_id
        self.h_frac = h_frac
        
        # 基础几何与时间参数
        self.dim = 2
        self.domain_length = 4.0
        self.h_bulk = h_bulk
        self.threshold_val = 1e-2
        self.dt = dt_initial
        self.time_max = total_time
        
        # UFL 基础张量
        self.identity_tensor = Identity(self.dim)
        
        # 按顺序初始化子模块
        self._setup_mesh_environment()
        self._init_solid_mechanics()
        self._init_fluid_hydraulics()
        self._init_phase_field_fracture()
        self._init_kinematics_and_energy_split()
        self._init_boundary_and_source_terms()

    def _setup_mesh_environment(self):
        # 这里的 h_frac 来自 __init__ 传入的值
        self.length_scale = Constant(2 * self.h_frac, name="length_scale")
        self.tau = Constant(self.dt, name="time_step_tau")
        
        if self.scenario == 1:
            import grids.center_crack as mesh_module
            self.model_name = f"center_crack_hf{self.h_frac}"
            self.msh_filepath = mesh_module.build_fracture_mesh(
                size_bulk=self.h_bulk, 
                size_crack=self.h_frac, 
                width=self.domain_length, 
                height=self.domain_length,
                output_name=self.model_name
            )
        elif self.scenario == 2:
            # 💡 核心对接：引入算例二模块
            import grids.intersecting_cracks as mesh_module
            self.model_name = f"intersecting_cracks_hf{self.h_frac}"
            # 汇合需要爬坡和扩展，作者设定的最大时间往往更长
            if self.time_max == 10:  # 如果外部没特别传入，覆盖为 25
                self.time_max = 25
            self.msh_filepath = mesh_module.build_fracture_mesh(
                size_bulk=self.h_bulk, 
                size_crack=self.h_frac, 
                width=self.domain_length, 
                height=self.domain_length,
                output_name=self.model_name
            )
        else:
            raise ValueError(f"Unknown scenario ID: {self.scenario}")
            
        self.mesh_module = mesh_module

    def _init_solid_mechanics(self):
        """固体力学（多孔弹性骨架）参数"""
        youngs_modulus = 1e8
        poisson_ratio = 0.2
        
        # 计算拉梅常数
        lame_lambda_val = youngs_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))
        lame_mu_val = youngs_modulus / (2 * (1 + poisson_ratio))
        
        self.lame_lambda = Constant(lame_lambda_val, name="lame_lambda")
        self.lame_mu     = Constant(lame_mu_val, name="lame_mu")
        
        # Biot 孔隙弹性参数
        self.biot_modulus = Constant(1e8, name="biot_modulus_M")
        self.biot_alpha   = Constant(1.0, name="biot_coefficient_alpha")

    def _init_fluid_hydraulics(self):
        """流体水力学参数"""
        self.viscosity = Constant(1e-3, name="fluid_viscosity")
        
        # 基质渗透率 (张量形式)
        self.perm_matrix_scalar = Constant(1e-12, name="matrix_permeability_K0")
        self.perm_matrix_tensor = self.perm_matrix_scalar * self.identity_tensor
        
        # 裂缝流动控制参数
        self.residual_aperture = Constant(1e-14, name="min_residual_aperture_omega0")
        self.leak_off_coef     = Constant(1e2, name="leak_off_coefficient_beta0")
        
        # 定义 UFL Lambda 函数计算断裂带的有效宽度 (带物理截断)
        self.calc_aperture = lambda u_plus, u_minus, normal: conditional(
            dot(u_minus, normal) - dot(u_plus, normal) > 0, 
            dot(u_minus, normal) - dot(u_plus, normal), 
            0
        ) + self.residual_aperture

        # 裂缝传导率 (基于立方定律 w^2 / 12)
        self.calc_fracture_transmissibility = lambda aperture: aperture**2 / 12.0
        # 基质法向渗透率提取
        self.calc_normal_permeability = lambda normal: dot(normal, dot(self.perm_matrix_tensor, normal))

    def _init_phase_field_fracture(self):
        """相场断裂力学参数与退化函数"""
        self.fracture_toughness = Constant(1e3, name="critical_energy_g_c")
        self.residual_stiffness = Constant(1e-12, name="numerical_residual_k")
        
        # 相场退化函数 g(d) = (1-k)*d^2 + k (对应原版的 A(d))
        self.degradation_func = lambda d: (1 - self.residual_stiffness) * d**2 + self.residual_stiffness
        self.degradation_deriv = lambda d: 2 * (1 - self.residual_stiffness) * d

    def _init_kinematics_and_energy_split(self):
        """运动学定义与基于 Amor 的体积-偏置应变能拆分"""
        # 对称应变张量
        self.sym_strain = lambda u: 0.5 * (grad(u) + grad(u).T)
        
        # 应变迹的拉压拆分 (Traces)
        trace_positive = lambda u: conditional(div(u) > 0, div(u), 0)
        trace_negative = lambda u: conditional(div(u) < 0, div(u), 0)
        
        # 应力拆分 (Amor Volumetric-Deviatoric Split)
        bulk_modulus_term = 2.0 / self.dim * self.lame_mu + self.lame_lambda
        
        self.stress_active = lambda u: (bulk_modulus_term) * trace_positive(u) * self.identity_tensor + \
                                       2 * self.lame_mu * (self.sym_strain(u) - 1.0 / self.dim * div(u) * self.identity_tensor)
        
        self.stress_passive = lambda u: (bulk_modulus_term) * trace_negative(u) * self.identity_tensor
        
        # 应变能密度拆分
        self.energy_active  = lambda u: 0.5 * inner(self.stress_active(u), self.sym_strain(u))
        self.energy_passive = lambda u: 0.5 * inner(self.stress_passive(u), self.sym_strain(u))

    def _init_boundary_and_source_terms(self):
        """边界条件识别与源项注入"""
        self.inj_pressure_scale = Constant(5e-3, name="injection_pressure_scale")
        self.source_shape_param = Constant(1e3, name="gaussian_source_d0")
        
        # 高斯分布点源 (用于中心注水)
        gaussian_source = lambda center: (lambda x: self.inj_pressure_scale * self.source_shape_param / 3.14 * exp(-self.source_shape_param * dot(x - as_vector(center), x - as_vector(center))))
        self.fluid_source_term = lambda x: gaussian_source([2, 2])(x)
        self.accumulated_injected_work = None
        
        # 外部狄利克雷边界判定器 (四周边界)
        L = self.domain_length
        self.is_dirichlet_boundary = lambda x: conditional(x[0] < 1e-6, 1, 0) + \
                                               conditional(x[0] > L - 1e-6, 1, 0) + \
                                               conditional(x[1] < 1e-6, 1, 0) + \
                                               conditional(x[1] > L - 1e-6, 1, 0)
        # 初始条件占位
        self.u_dirichlet_val = [0, 0]
        self.u_initial_val = [0, 0]
        self.p_matrix_initial = 0
        self.p_frac_initial = 0

    # ==========================================
    # 3. 全局能量与做功积分泛函
    # ==========================================

    def compute_total_energy(self, model, dh_current):
        """计算系统当前时刻的总能量 (弹性能 + 断裂能 + 流体压缩能)"""
        # 💡 使用新架构提取：2D混合场提取位移(前两维)和压力(第三维)
        u = as_vector([model.sol_current[0], model.sol_current[1]])
        p_m = model.sol_current[2]
        p_f = model.p_frac_field
        w = model.fracture_aperture
        
        # 裂缝表面能密度函数 gamma_l
        gamma_l = lambda d: 1.0/(2*self.length_scale) * (1-d)**2 + self.length_scale/2.0 * dot(grad(d), grad(d))
        
        # 2D 基质体积分
        bulk_energy = integrate(model.grid, 
                                self.degradation_func(dh_current) * self.energy_active(u) + 
                                self.energy_passive(u) + 
                                p_m**2 / (2 * self.biot_modulus) + 
                                self.fracture_toughness * gamma_l(dh_current), 
                                order=2)
        
        # 1D 裂缝骨架积分
        fracture_energy = integrate(model.igrid, 
                                    w * p_f**2 / (2 * self.biot_modulus) + 
                                    self.fracture_toughness, 
                                    order=2)
        
        return bulk_energy + fracture_energy

    def compute_injected_work(self, model, update_history=False):
        """计算注入流体对系统做的总功 (历史累加)"""
        # 💡 使用新架构提取
        p_m = model.sol_current[2]
        p_f = model.p_frac_field
        w = model.fracture_aperture
        
        # 💡 注意: 原来的 model.space 改为了现在的 combined_space, 所以这里调用 space_combined
        x_bulk = SpatialCoordinate(model.space_combined)
        x_frac = SpatialCoordinate(model.ispace)

        # 初始化 0 时刻的基础能量
        if self.accumulated_injected_work is None:
            self.accumulated_injected_work = integrate(model.igrid, self.fracture_toughness, order=0)

        current_work = self.accumulated_injected_work
        # 本时间步内 2D 和 1D 源项注入带来的做功增量
        current_work += self.dt * integrate(model.grid, p_m * self.fluid_source_term(x_bulk), order=5)
        current_work += self.dt * integrate(model.igrid, p_f * w * self.fluid_source_term(x_frac), order=5)

        if update_history:
            self.accumulated_injected_work = current_work

        return current_work