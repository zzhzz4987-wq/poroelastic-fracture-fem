import io
import numpy as np
from dune.fem import adapt
from dune.generator import algorithm

def update_fracture_topology(damage_field, interface_pressures=None, crack_threshold=0.01, verbose_output=False):
    """
    监测相场损伤值，当单元边界的损伤程度越过阈值时，在 DUNE 底层网格中动态插入 1D 离散裂缝界面。
    """
    # ==========================================
    # C++ 核心逻辑：用于 JIT 编译的高速拓扑搜索算法
    # ==========================================
    cpp_logic = """
    #include <iostream>
    #include <algorithm>

    template <class Grid, class GridView, class DamageFunc>
    bool insert_fracture_interface(Grid& grid, GridView& gridView, const DamageFunc& damage_field, const double crack_threshold, const bool verbose_output)
    {
        bool is_topology_changed = false;
        
        // 绑定局部评价器
        typename DamageFunc::LocalFunctionType local_damage( damage_field );
        typename DamageFunc::RangeType val_inside, val_outside;

        // Lambda 闭包：判断是否需要在此交界面生成裂缝
        auto check_fracture_criterion = [&] (const auto& intersection) {
            const auto& intersect_geo = intersection.geometry();

            // 获取内侧单元的损伤值
            const auto& geo_in = intersection.inside().geometry();
            local_damage.bind(intersection.inside());
            local_damage.evaluate(geo_in.local(intersect_geo.center()), val_inside);

            // 获取外侧单元的损伤值
            const auto& geo_out = intersection.outside().geometry();
            local_damage.bind(intersection.outside());
            local_damage.evaluate(geo_out.local(intersect_geo.center()), val_outside);

            // 当两侧平均损伤值低于阈值时，判定为物理断裂
            return (0.5 * (val_inside + val_outside) < crack_threshold);
        };

        // 遍历整个网格面，注入降维拓扑
        for (const auto& elem : elements(gridView)) {
            for (const auto& intersect : intersections(gridView, elem)) {
                if (!grid.isInterface(intersect) && !intersect.boundary() && check_fracture_criterion(intersect)) {
                    if (verbose_output) {
                        std::cout << " [网格演化] 在坐标 (" << intersect.geometry().center() << ") 处插入新的裂缝流形" << std::endl;
                    }
                    grid.addInterface(intersect);
                    is_topology_changed = true;
                }
            }
        }
        return is_topology_changed;
    }
    """
    
    # ==========================================
    # Python 前处理：缓存裂缝水压的极值与均值
    # ==========================================
    if interface_pressures is not None:
        p_current, p_history = interface_pressures
        p_avg = np.mean(p_current.as_numpy)
        p_min = np.min(p_current.as_numpy)
        p_max = np.max(p_current.as_numpy)

    # 触发 DUNE 的即时编译与执行
    topology_changed = algorithm.run(
        'insert_fracture_interface', io.StringIO(cpp_logic), 
        damage_field.grid.hierarchicalGrid, damage_field.grid, 
        damage_field, crack_threshold, verbose_output
    )

    # ==========================================
    # Python 后处理：网格内存重适应与新生裂缝的“物理继承”
    # ==========================================
    if topology_changed and interface_pressures is not None:
        # 1. 指示 DUNE 为新生界面分配自由度内存
        adapt([p_current, p_history])

        # 2. 清洗新分配内存中的“脏数据”(处理越界值和 NaN 造成的牛顿法发散)
        def sanitize_pressure_field(p_field):
            arr = p_field.as_numpy
            arr[arr < p_min] = p_avg
            arr[arr > p_max] = p_avg
            arr[np.isnan(arr)] = p_avg

        sanitize_pressure_field(p_current)
        sanitize_pressure_field(p_history)

    return topology_changed